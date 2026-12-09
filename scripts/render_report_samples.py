"""Render synthetic sample HTML reports for docs/assets/."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from xlaxiom.assertions import diff as compute_numerical_diff
from xlaxiom.hf import CheckpointParityReport
from xlaxiom.ui import generate_checkpoint_html, generate_visualizer_html

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Single-tensor visualizer sample (subtle drift + a few spikes)
    ref = rng.standard_normal((128, 64), dtype=np.float32)
    cand = ref + rng.normal(0.0, 2e-4, size=ref.shape).astype(np.float32)
    cand[0, :4] += np.array([1.5e-2, -2.1e-2, 8.0e-3, -1.2e-2], dtype=np.float32)
    diff = compute_numerical_diff(cand, ref, rtol=1e-4, atol=1e-5)
    vis_html = generate_visualizer_html(
        diff, title="XLAxiom Sample — Attention Output Tensor Diff"
    )
    (ASSETS / "report-sample-visualizer.html").write_text(vis_html, encoding="utf-8")

    # 2. Multi-layer checkpoint parity dashboard sample
    layer_specs = [
        ("model.embed_tokens.weight", (320, 64), 0.0),
        ("model.layers.0.self_attn.q_proj.weight", (64, 64), 1e-6),
        ("model.layers.0.self_attn.k_proj.weight", (64, 64), 1e-6),
        ("model.layers.0.self_attn.v_proj.weight", (64, 64), 2e-6),
        ("model.layers.0.self_attn.o_proj.weight", (64, 64), 3e-5),
        ("model.layers.0.mlp.gate_proj.weight", (128, 64), 5e-5),
        ("model.layers.0.mlp.up_proj.weight", (128, 64), 4e-5),
        ("model.layers.0.mlp.down_proj.weight", (64, 128), 3.5e-2),
        ("model.layers.1.self_attn.q_proj.weight", (64, 64), 2e-6),
        ("model.layers.1.mlp.down_proj.weight", (64, 128), 8.0e-3),
        ("model.norm.weight", (64,), 1e-7),
        ("lm_head.weight", (320, 64), 1.8e-2),
    ]
    weight_diffs = []
    matched = 0
    regressed = 0
    for name, shape, noise in layer_specs:
        a = rng.standard_normal(shape, dtype=np.float32)
        b = a if noise == 0.0 else (a + rng.normal(0.0, noise, size=shape).astype(np.float32))
        d = compute_numerical_diff(b, a, rtol=1e-3, atol=1e-4)
        weight_diffs.append((name, d))
        if d.is_close:
            matched += 1
        else:
            regressed += 1

    report = CheckpointParityReport(
        is_identical=(regressed == 0),
        total_weights=len(weight_diffs),
        matched_weights=matched,
        regressed_weights=regressed,
        missing_keys=(),
        extra_keys=(),
        weight_diffs=tuple(weight_diffs),
    )
    ckpt_html = generate_checkpoint_html(
        report, title="XLAxiom Sample — Checkpoint Parity Dashboard (BF16 vs FP8)"
    )
    (ASSETS / "report-sample-checkpoint.html").write_text(ckpt_html, encoding="utf-8")
    print("Wrote sample reports to", ASSETS)


if __name__ == "__main__":
    main()
