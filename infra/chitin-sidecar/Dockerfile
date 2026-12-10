FROM nvidia/cuda:12.6.0-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    procps \
    iproute2 \
    util-linux \
    cron \
    ca-certificates \
    jq \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /chitin
COPY chitin /chitin/chitin
RUN chmod +x /chitin/chitin

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    RUST_LOG=info

ENTRYPOINT ["/chitin/chitin"]
CMD ["/chitin/config/sidecar.toml"]
