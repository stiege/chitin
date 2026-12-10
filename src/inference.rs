use crate::types::InferenceMetrics;
use anyhow::{Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::token::logit_bias::LlamaLogitBias;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

/// Handle to a loaded GGUF model via llama-cpp-rs.
pub struct Model {
    pub name: String,
    model: LlamaModel,
    backend: LlamaBackend,
    context_size: u32,
    threads: u32,
}

/// Result of a single inference call.
pub struct InferenceResult {
    pub raw_output: String,
    pub metrics: InferenceMetrics,
}

impl Model {
    /// Load a GGUF model from disk.
    pub fn load(path: &Path, context_size: u32, threads: u32) -> Result<Self> {
        let name = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();

        tracing::info!(model = %name, "loading model from {}", path.display());

        let backend =
            LlamaBackend::init().context("failed to initialise llama.cpp backend")?;

        // Offload all layers to GPU
        let model_params = LlamaModelParams::default().with_n_gpu_layers(99);
        let model = LlamaModel::load_from_file(&backend, path, &model_params)
            .map_err(|e| anyhow::anyhow!("failed to load model: {e}"))?;

        tracing::info!(model = %name, "model loaded");

        Ok(Self {
            name,
            model,
            backend,
            context_size,
            threads,
        })
    }

    /// Wrap a prompt in the Qwen2.5 chat template.
    /// The prompt from orchestrator.rs contains both the system instruction and user content,
    /// separated by the "=== SYSTEM STATE ===" marker.
    fn apply_chat_template(prompt: &str) -> String {
        // Split into system instruction and user content at the state marker
        let (system, user) = if let Some(idx) = prompt.find("=== SYSTEM STATE ===") {
            (prompt[..idx].trim(), &prompt[idx..])
        } else {
            ("You are a security triage agent.", prompt.trim())
        };

        format!(
            "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        )
    }

    /// Run inference with the given prompt. Returns raw text output and metrics.
    pub fn infer(&self, prompt: &str) -> Result<InferenceResult> {
        tracing::debug!(model = %self.name, prompt_len = prompt.len(), "running inference");

        let start = Instant::now();

        // Create context for this inference
        let batch_size: u32 = 512;
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.context_size))
            .with_n_batch(batch_size)
            .with_n_threads(self.threads as i32)
            .with_n_threads_batch(self.threads as i32);

        let mut ctx = self
            .model
            .new_context(&self.backend, ctx_params)
            .map_err(|e| anyhow::anyhow!("failed to create context: {e}"))?;

        // Apply chat template and tokenize
        let templated = Self::apply_chat_template(prompt);
        let tokens = self
            .model
            .str_to_token(&templated, AddBos::Always)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;

        let n_prompt = tokens.len();
        tracing::debug!(model = %self.name, prompt_tokens = n_prompt, "prompt tokenized");

        // Check prompt fits in context (leave room for generation)
        if n_prompt >= self.context_size as usize {
            anyhow::bail!(
                "prompt ({n_prompt} tokens) exceeds context window ({})",
                self.context_size
            );
        }

        // Feed prompt tokens in batches of batch_size
        let bs = batch_size as usize;
        let mut batch = LlamaBatch::new(bs, 1);
        let mut pos = 0usize;

        while pos < n_prompt {
            batch.clear();
            let end = (pos + bs).min(n_prompt);
            for i in pos..end {
                let is_last = i == n_prompt - 1;
                batch
                    .add(tokens[i], i as i32, &[0], is_last)
                    .map_err(|e| anyhow::anyhow!("batch add failed: {e}"))?;
            }
            ctx.decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("prompt decode failed at pos {pos}: {e}"))?;
            pos = end;
        }

        // Ban backtick tokens — outputs must be raw JSON, never markdown-fenced.
        // Token 63 = ` (single backtick), 73594 = ``` (triple backtick) in Qwen2.5 vocab.
        let n_vocab = self.model.n_vocab();
        let backtick_bans = [
            LlamaLogitBias::new(LlamaToken(63), f32::NEG_INFINITY),
            LlamaLogitBias::new(LlamaToken(73594), f32::NEG_INFINITY),
        ];

        // Autoregressive generation: ban backticks, apply repetition penalty, then greedy sample
        let mut sampler = LlamaSampler::chain_simple([
            LlamaSampler::logit_bias(n_vocab, &backtick_bans),
            LlamaSampler::penalties(
                64,   // penalty_last_n: penalise last 64 tokens
                1.1,  // penalty_repeat: 1.1x penalty for repeated tokens
                0.0,  // penalty_freq: disabled
                0.0,  // penalty_present: disabled
            ),
            LlamaSampler::greedy(),
        ]);
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        let mut output = String::new();
        let mut n_cur = n_prompt as i32;
        let mut tokens_generated: u32 = 0;
        // Measured confidence signals, accumulated over generated (non-EOG) tokens.
        // Raw model distribution — logit-bias and penalty adjustments are runtime
        // policy, not model-emitted confidence, so we read pre-sampler logits.
        let mut logprob_sum: f64 = 0.0;
        let mut entropy_sum: f64 = 0.0;

        // Generate up to remaining context window
        let max_gen = (self.context_size as i32 - n_prompt as i32).max(0).min(2048);

        while n_cur < n_prompt as i32 + max_gen {
            // Snapshot the model's next-token distribution BEFORE sampling. The
            // sampler chain will mutate logits for bias/penalty purposes; we want
            // the model's own confidence, not the policy-adjusted distribution.
            let (step_entropy, step_log_probs) = {
                let raw_logits = ctx.get_logits_ith(batch.n_tokens() - 1);
                let log_probs = log_softmax(raw_logits);
                let entropy = shannon_entropy_from_log_probs(&log_probs);
                (entropy, log_probs)
            };

            let token = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(token);

            // Check for end of sequence
            if self.model.is_eog_token(token) {
                break;
            }

            // Accumulate measured confidence over successfully generated tokens.
            let sampled_idx = token.0 as usize;
            let step_logprob = step_log_probs
                .get(sampled_idx)
                .copied()
                .unwrap_or(0.0) as f64;
            logprob_sum += step_logprob;
            entropy_sum += step_entropy as f64;

            // Decode token to text
            let piece = self
                .model
                .token_to_piece(token, &mut decoder, true, None)
                .unwrap_or_default();
            output.push_str(&piece);
            tokens_generated += 1;

            // Stop once the top-level JSON object is fully closed (depth reaches 0).
            // Only check when the trimmed output ends with '}' to avoid scanning every token.
            if output.trim_end().ends_with('}') {
                let start = output.find('{').unwrap_or(0);
                let depth: i32 = output[start..].chars().fold(0, |d, c| match c {
                    '{' => d + 1,
                    '}' => d - 1,
                    _ => d,
                });
                if depth == 0 {
                    break;
                }
            }

            // Prepare next batch
            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| anyhow::anyhow!("batch add failed: {e}"))?;

            ctx.decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;

            n_cur += 1;
        }

        let inference_ms = start.elapsed().as_millis() as u64;
        let mean_logprob = if tokens_generated > 0 {
            (logprob_sum / tokens_generated as f64) as f32
        } else {
            0.0
        };
        let output_entropy = if tokens_generated > 0 {
            (entropy_sum / tokens_generated as f64) as f32
        } else {
            0.0
        };

        // Check if output parses as JSON (our contract requires JSON)
        let trimmed = output.trim();
        let parse_success = if let Some(start) = trimmed.find('{') {
            if let Some(end) = trimmed.rfind('}') {
                serde_json::from_str::<serde_json::Value>(&trimmed[start..=end]).is_ok()
            } else {
                false
            }
        } else {
            false
        };

        tracing::debug!(
            model = %self.name,
            tokens_generated,
            inference_ms,
            parse_success,
            "inference complete"
        );

        Ok(InferenceResult {
            raw_output: output,
            metrics: InferenceMetrics {
                mean_logprob,
                output_entropy,
                parse_success,
                inference_ms,
                tokens_generated,
            },
        })
    }

    /// Unload the model, freeing memory.
    pub fn unload(self) {
        tracing::info!(model = %self.name, "unloading model");
        // Drop is implicit — llama-cpp-rs frees on drop.
    }
}

/// Numerically-stable log-softmax over a raw logit slice.
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&l| (l - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&l| l - log_z).collect()
}

/// Shannon entropy H = -Σ p_i · log p_i, computed from log-probabilities.
/// Uses natural log — units are nats, not bits.
fn shannon_entropy_from_log_probs(log_probs: &[f32]) -> f32 {
    -log_probs.iter().map(|&lp| lp.exp() * lp).sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_sums_to_one() {
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let lp = log_softmax(&logits);
        let sum_p: f32 = lp.iter().map(|x| x.exp()).sum();
        assert!((sum_p - 1.0).abs() < 1e-5, "sum of probs = {sum_p}");
    }

    #[test]
    fn log_softmax_is_stable_for_large_logits() {
        // Without subtracting the max, exp(1000) overflows to +inf.
        // f32 precision at magnitude ~1000 is ~1e-4, so tolerance is loose.
        let logits = vec![1000.0, 1001.0, 999.0];
        let lp = log_softmax(&logits);
        assert!(lp.iter().all(|x| x.is_finite()), "non-finite log-prob");
        let sum_p: f32 = lp.iter().map(|x| x.exp()).sum();
        assert!(
            (sum_p - 1.0).abs() < 1e-3,
            "probs should normalise; got sum={sum_p}"
        );
        // Element at index 1 must be the highest log-prob (largest logit).
        assert!(lp[1] > lp[0] && lp[1] > lp[2]);
    }

    #[test]
    fn entropy_of_uniform_distribution() {
        // Uniform over N: H = log N (nats). For N=4: H = ln 4 ≈ 1.3863.
        let logits = vec![0.0, 0.0, 0.0, 0.0];
        let lp = log_softmax(&logits);
        let h = shannon_entropy_from_log_probs(&lp);
        assert!(
            (h - 4f32.ln()).abs() < 1e-5,
            "expected ln(4) ≈ {}, got {h}",
            4f32.ln()
        );
    }

    #[test]
    fn entropy_of_peaked_distribution_is_small() {
        // One logit dominates → entropy should be close to 0.
        let logits = vec![0.0, 10.0, 0.0, 0.0];
        let lp = log_softmax(&logits);
        let h = shannon_entropy_from_log_probs(&lp);
        assert!(h < 0.01, "expected near-zero entropy for peaked dist, got {h}");
    }

    #[test]
    fn entropy_is_non_negative() {
        let logits = vec![-1.0, 0.5, 0.2, 3.7, 2.1];
        let lp = log_softmax(&logits);
        let h = shannon_entropy_from_log_probs(&lp);
        assert!(h >= 0.0, "entropy must be non-negative, got {h}");
    }
}
