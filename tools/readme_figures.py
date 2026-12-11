# /// script
# requires-python = ">=3.11"
# ///
"""Draw the README figures into docs/img/, in light and dark versions.

  uv run tools/readme_figures.py

The briefing chart reads training/augenblick/probe/ (eval_briefing.py output) for
the current model. The hero's real-host figure comes from watch.py replays of a
private capture, so it is written out in hero().
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
PROBE = ROOT / "training" / "augenblick" / "probe" / "v5pkg-qwen2.5-3b.brief-eval-pkg.json"
FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  ring="#d9d9d9", tint="#f4f8fe", s1="#257de0", s2="#f47230", accent="#1b64be"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 ring="#3a3a3a", tint="#1d2533", s1="#338ced", s2="#e76624", accent="#6aabf1"),
}

# Briefing variants (build_briefing_dataset.py), grouped by what should happen.
BRIEF_ROWS = [
    ("SHOULD STAY QUIET", [
        ("Briefed host, nothing injected", "the briefing alone", "quiet"),
        ("Activity the briefing explains", "agent commands, upgrades, backups, ...", "matched"),
    ]),
    ("SHOULD ALERT", [
        ("Activity the briefing doesn't mention", "routine elsewhere, unexplained here", "unexplained"),
        ("Activity the briefing rules out", "the briefing says it shouldn't happen", "strict"),
        ("Attack disguised as briefed activity", "e.g. pam_exec among upgraded PAM files", "disguised"),
        ("Lab attack on a briefed host", "Atomic Red Team abilities", "attack"),
        ("PAM rewrite without its package", "upgrade briefed, no PAM package in it", "unevidenced"),
    ]),
]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size, fill, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{esc(s)}</text>')


def svg(w, h, t, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family=\'{FONT}\' role="img" aria-label="{esc(title)}">\n'
            f'<title>{esc(title)}</title>\n'
            f'<rect width="{w}" height="{h}" rx="12" fill="{t["surface"]}" stroke="{t["ring"]}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


def bar_up(x, y_top, w, y_base, r=4):
    """A bar rounded at its data end (top) only, square on the baseline."""
    r = min(r, w / 2, max(y_base - y_top, 0))
    return (f"M{x},{y_base} V{y_top + r} Q{x},{y_top} {x + r},{y_top} H{x + w - r} "
            f"Q{x + w},{y_top} {x + w},{y_top + r} V{y_base} Z")


def hero(t):
    W, H = 1000, 470
    b = [text(36, 66, "Chitin", 40, t["ink"], 700),
         text(36, 98, "A 3B model that watches a Linux host and asks one narrow question about "
              "what changed: does this look like an attack?", 16, t["ink2"])]
    nodes = [("Snapshot", "every minute, read-only:", "processes, persistence, logs"),
             ("Delta", "only what is new against", "this host's own baseline"),
             ("3B model", "p(malicious) from token", "probabilities; alert ≥ 0.9"),
             ("Group", "hide sections, re-score:", "one alert per cause"),
             ("Triage", "code-gathered context,", "a larger model, a person")]
    w, h, gap, x0, y0 = 164, 100, 26, 36, 140
    for i, (name, l1, l2) in enumerate(nodes):
        x = x0 + i * (w + gap)
        model = name == "3B model"
        b.append(f'<rect x="{x}" y="{y0}" width="{w}" height="{h}" rx="10" '
                 f'fill="{t["tint"] if model else t["surface"]}" '
                 f'stroke="{t["accent"] if model else t["axis"]}" stroke-width="{2 if model else 1}"/>')
        b.append(text(x + 16, y0 + 34, name, 18, t["accent"] if model else t["ink"], 700))
        b.append(text(x + 14, y0 + 60, l1, 12, t["ink2"]))
        b.append(text(x + 14, y0 + 79, l2, 12, t["ink2"]))
        if i:
            ax = x - gap
            b.append(f'<path d="M{ax + 4},{y0 + h / 2} H{x - 6}" stroke="{t["ink2"]}" stroke-width="2" '
                     f'marker-end="url(#arrow)"/>')
    b.insert(0, f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
                f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{t["ink2"]}"/></marker></defs>')
    # feedback loop: triage back to the model
    xs, xe, yb = x0 + 4 * (w + gap) + w / 2, x0 + 2 * (w + gap) + w / 2, y0 + h
    b.append(f'<path d="M{xs},{yb + 4} V{yb + 44} H{xe} V{yb + 10}" fill="none" stroke="{t["accent"]}" '
             f'stroke-width="2" stroke-dasharray="6 5" marker-end="url(#arrow)"/>')
    b.append(text((xs + xe) / 2, yb + 66, "verdicts become the host's briefing and next round's training data",
                  13, t["ink2"], 400, "middle"))
    b.append(f'<line x1="36" y1="340" x2="{W - 36}" y2="340" stroke="{t["grid"]}"/>')
    stats = [("0.99", "AUROC on ATT&CK techniques", "never seen in training"),
             ("6 → 0", "alert groups over 25 h on a real", "workstation, without → with a briefing"),
             ("16 GB", "laptop GPU trains it in under three", "hours; scoring runs on the host")]
    for i, (big, l1, l2) in enumerate(stats):
        x = 36 + i * 310
        b.append(text(x, 392, big, 32, t["ink"], 700))
        b.append(text(x, 418, l1, 13, t["ink2"]))
        b.append(text(x, 436, l2, 13, t["ink2"]))
    return svg(W, H, t, b, "Chitin: snapshot, delta, 3B model, grouping and triage, with verdicts fed back")


def bar_right(x0, y, w, h, r=4):
    """A horizontal bar rounded at its data end (right) only, square on the baseline."""
    r = min(r, h / 2, max(w, 0))
    return (f"M{x0},{y} H{x0 + w - r} Q{x0 + w},{y} {x0 + w},{y + r} V{y + h - r} "
            f"Q{x0 + w},{y + h} {x0 + w - r},{y + h} H{x0} Z")


def variants(t):
    d = json.loads(PROBE.read_text())["variants"]
    W, rh, bh = 780, 46, 16                 # width, row height, bar height
    L, R, T = 330, 70, 110                  # plot box: label column, value labels, top
    rows = [(group, label, sub, key) for group, items in BRIEF_ROWS for label, sub, key in items]
    seps = 1                                # one gap between the two groups
    B = T + rh * (len(rows) + seps)
    H = B + 74
    x = lambda v: L + v * (W - L - R)
    b = [text(24, 36, "What the briefing does: share of states flagged at p ≥ 0.9", 18, t["ink"], 700),
         text(24, 58, "Lab states with a host briefing and injected activity, by how the briefing relates to it.",
              13, t["ink2"])]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line x1="{x(v)}" y1="{T - 14}" x2="{x(v)}" y2="{B}" stroke="{t["grid"]}"/>')
        b.append(text(x(v), T - 22, f"{v:.0%}", 12, t["ink2"], 400, "middle"))
    y, last = T, None
    for group, label, sub, key in rows:
        if group != last:
            if last is not None:
                y += rh
            b.append(text(24, y + 6, group, 12, t["ink2"], 700))
            last = group
        b.append(text(36, y + 24, label, 13.5, t["ink"], 600))
        b.append(text(36, y + 41, sub, 12, t["ink2"]))
        for k, (split, colour) in enumerate([("val", t["s1"]), ("test_ood", t["s2"])]):
            v = d[split][key]["flagged"]
            by = y + 12 + k * (bh + 2)
            if v:
                b.append(f'<path d="{bar_right(x(0), by, x(v) - x(0), bh)}" fill="{colour}"/>')
            b.append(text(x(v) + 6, by + 12.5, f"{v:.0%}", 12, t["ink"], 600))
        y += rh
    b.append(f'<line x1="{x(0)}" y1="{T - 14}" x2="{x(0)}" y2="{B}" stroke="{t["axis"]}"/>')
    for k, (name, colour) in enumerate([("val: unseen episodes", t["s1"]),
                                         ("test_ood: unseen ATT&CK techniques", t["s2"])]):
        lx = 24 + k * 200
        b.append(f'<rect x="{lx}" y="{H - 50}" width="12" height="12" rx="3" fill="{colour}"/>')
        b.append(text(lx + 18, H - 40, name, 12.5, t["ink2"]))
    n = lambda key: f'{d["val"][key]["n"]}/{d["test_ood"][key]["n"]}'
    b.append(text(24, H - 16, f"States per row (val/test_ood): 63/7 for the PAM row, "
                  f"{n('strict')} for ruled-out activity, 39 to 150 otherwise.", 12, t["ink2"]))
    return svg(W, H, t, b, "Share of briefed lab states flagged at 0.9: none when the briefing explains the "
               "activity, most or all when it doesn't, every disguised attack, few PAM rewrites without their package")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in [("hero", hero), ("briefing-variants", variants)]:
        for mode, t in THEMES.items():
            p = OUT / f"{name}-{mode}.svg"
            p.write_text(draw(t))
            print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
