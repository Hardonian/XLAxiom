"""Build docs/site/index.html from docs/site/template.html and docs/experiments/*.json.

Only checked-in experiment evidence is summarized; nothing is invented. The large
metamorphic campaign JSON (~4.5 MB) is intentionally skipped.

Usage: python scripts/build_site.py
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "docs" / "experiments"
SITE = ROOT / "docs" / "site"
GPU_FILES = {
    "Tesla P40": "epyc-gpu-campaign-p40-2026-10-13.json",
    "Tesla V100": "epyc-gpu-campaign-v100-2026-10-13.json",
}


def load(name: str) -> dict | None:
    path = EXP / name
    if not path.exists() or path.stat().st_size > 1_000_000:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def version() -> str:
    text = (ROOT / "src" / "xlaxiom" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else "unknown"


def bar_chart(rows: list[tuple[str, float, float]], unit: str, labels: tuple[str, str]) -> str:
    """Grouped horizontal bars: rows of (label, a, b)."""
    width, row_h, left = 640, 34, 190
    height = row_h * len(rows) + 50
    peak = max([max(a, b) for _, a, b in rows] + [1e-12])
    scale = (width - left - 70) / peak
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" class="chart" '
        f'aria-label="{esc(labels[0])} vs {esc(labels[1])} ({esc(unit)})">'
    ]
    for i, (label, a, b) in enumerate(rows):
        y = 10 + i * row_h
        parts.append(
            f'<text x="{left - 10}" y="{y + 18}" text-anchor="end" class="lbl">{esc(label)}</text>'
        )
        for j, (val, cls) in enumerate(((a, "ba"), (b, "bb"))):
            w = max(val * scale, 1.5)
            yy = y + 3 + j * 13
            parts.append(
                f'<rect x="{left}" y="{yy}" width="{w:.1f}" height="11" rx="3" class="{cls}"/>'
            )
            parts.append(f'<text x="{left + w + 6:.1f}" y="{yy + 10}" class="val">{val:.3g}</text>')
    ly = height - 18
    parts.append(
        f'<rect x="{left}" y="{ly - 9}" width="12" height="10" rx="2" class="ba"/>'
        f'<text x="{left + 18}" y="{ly}" class="lbl">{esc(labels[0])}</text>'
        f'<rect x="{left + 170}" y="{ly - 9}" width="12" height="10" rx="2" class="bb"/>'
        f'<text x="{left + 188}" y="{ly}" class="lbl">{esc(labels[1])}</text>'
        f'<text x="{width - 8}" y="{ly}" text-anchor="end" class="val">{esc(unit)}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def stacked(segments: list[tuple[str, int, str]]) -> str:
    total = sum(n for _, n, _ in segments) or 1
    width, x = 640, 0.0
    out = [
        f'<svg viewBox="0 0 {width} 46" class="chart" role="img" '
        'aria-label="classification breakdown">'
    ]
    for label, n, cls in segments:
        w = width * n / total
        if n:
            out.append(f'<rect x="{x:.1f}" y="0" width="{w:.1f}" height="24" class="{cls}"/>')
            out.append(f'<text x="{x + 6:.1f}" y="40" class="lbl">{esc(label)}: {n}</text>')
        x += w
    out.append("</svg>")
    return "".join(out)


def card(title: str, stat: str, body: str, source: str) -> str:
    return (
        f'<article class="ev"><h3>{esc(title)}</h3><p class="stat">{stat}</p>{body}'
        f'<p class="src">Source: <a href="https://github.com/Hardonian/XLAxiom/blob/main/docs/experiments/{esc(source)}">'
        f"docs/experiments/{esc(source)}</a></p></article>"
    )


def build_evidence() -> str:
    cards: list[str] = []

    cpu = load("cpu-campaign-2026-10-12.json")
    if cpu:
        nj, ej = cpu["numpy_vs_jit_counts"], cpu["eager_vs_jit_counts"]
        other = lambda c: sum(v for k, v in c.items() if k != "pass")  # noqa: E731
        body = (
            "<p>NumPy vs JAX JIT</p>"
            + stacked([("pass", nj["pass"], "ok"), ("other", other(nj), "bad")])
            + "<p>JAX eager vs JIT</p>"
            + stacked([("pass", ej["pass"], "ok"), ("other", other(ej), "bad")])
            + f'<p class="note">{cpu["completed_cases"]} generated workloads, '
            f"seed {cpu['configuration']['seed']}, {cpu['duration_s']:.1f}s on "
            f"{esc(cpu['platform'])}. Generated workloads are trusted bounded graphs.</p>"
        )
        cards.append(
            card(
                "CPU discovery campaign",
                f"{nj['pass']}/{cpu['completed_cases']} agree",
                body,
                "cpu-campaign-2026-10-12.json",
            )
        )

    for device, fname in GPU_FILES.items():
        data = load(fname)
        if not data:
            continue
        rows = []
        for case in data["cpu_vs_gpu_cases"]:
            t = case["timings"]
            rows.append(
                (
                    f"{case['family']} (seed {case['seed']})",
                    t["cpu_jit"]["median_ms"],
                    t["gpu_jit"]["median_ms"],
                )
            )
        total = len(data["cpu_vs_gpu_cases"]) + len(data["gpu_eager_vs_jit_cases"])
        maxerr = max(
            m["max_absolute_error"]
            for c in data["cpu_vs_gpu_cases"]
            for m in c["numpy_vs_gpu_jit"]["metrics"]
        )
        body = (
            bar_chart(rows, "median ms (steady state)", ("JAX CPU JIT", f"JAX GPU JIT ({device})"))
            + f'<p class="note">{data["pass_count"]}/{total} comparisons pass; '
            f"max NumPy-vs-GPU abs error {maxerr:.3g}; "
            f"{len(data['anomalies'])} anomalies. Compute capability "
            f"{esc(data['device']['compute_capability'])}, no CPU fallback. "
            "Tiny bounded kernels: timings show launch overhead, not throughput.</p>"
        )
        cards.append(
            card(
                f"Real-GPU campaign: {device}",
                f"{data['pass_count']}/{total} pass",
                body,
                fname,
            )
        )

    xd = load("epyc-cross-device-consistency-2026-10-13.json")
    if xd:
        rows = "".join(
            f"<tr><td>{esc(k)}</td><td>{w['p40_value']:.10g}</td><td>{w['v100_value']:.10g}</td>"
            f"<td>{'identical' if w['values_match'] else 'MISMATCH'}</td></tr>"
            for k, w in xd["workloads"].items()
        )
        s = xd["summary"]
        body = (
            "<table><thead><tr><th>Workload</th><th>P40</th>"
            "<th>V100</th><th>Result</th></tr></thead>"
            f'<tbody>{rows}</tbody></table><p class="note">{esc(xd["host"])}. '
            f"Placement verified: {s['placement_verified']}.</p>"
        )
        cards.append(
            card(
                "Cross-device consistency",
                f"{s['matching']}/{s['workload_count']} bit-identical",
                body,
                "epyc-cross-device-consistency-2026-10-13.json",
            )
        )

    mx = load("matrix-0.11.json")
    if mx:
        rows = "".join(
            f"<tr><td>{esc(r['environment']['name'])}</td>"
            f"<td>{esc(r['comparison']['classification'])}</td>"
            f"<td>{r['comparison']['metrics'][0]['max_absolute_error']:.3g}</td>"
            f"<td>{r['comparison']['metrics'][0]['max_relative_error']:.3g}</td></tr>"
            for r in mx["results"]
        )
        pair = mx["pairwise"][0]
        body = (
            "<table><thead><tr><th>Isolated env</th><th>Class</th>"
            "<th>Max abs</th><th>Max rel</th></tr></thead>"
            f'<tbody>{rows}</tbody></table><p class="note">'
            f"Case <code>{esc(mx['case'])}</code> is a <strong>synthetic control</strong> "
            "with an injected fault: XLAxiom must detect it in every version. "
            f"Pairwise verdict: {esc(pair['classification'])} ({esc(pair['reason'])}).</p>"
        )
        cards.append(
            card(
                "JAX version matrix (synthetic control)",
                "detected in 2/2 envs",
                body,
                "matrix-0.11.json",
            )
        )

    return "\n".join(cards)


def main() -> None:
    template = (SITE / "template.html").read_text(encoding="utf-8")
    out = template.replace("{{EVIDENCE}}", build_evidence()).replace("{{VERSION}}", esc(version()))
    (SITE / "index.html").write_text(out, encoding="utf-8")
    print(f"wrote {SITE / 'index.html'} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
