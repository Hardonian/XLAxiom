# SPDX-License-Identifier: Apache-2.0
"""Interactive tensor diff visualizer and offline HTML dashboard generator.

Generates standalone, responsive single-file dashboards with an inline-SVG error-percentile
chart, KPI cards, a per-layer drift heatmap, a sortable/searchable layer table, and a
copyable forensic reproduction script. The output has no external assets or scripts, so it
renders identically offline, in Jupyter (``_repr_html_``), and when printed.
"""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

from .assertions import NumericalDiff

if TYPE_CHECKING:
    from .hf import CheckpointParityReport

# SNR thresholds (dB) used to grade per-tensor drift.
_SNR_PASS_DB = 60.0
_SNR_WARN_DB = 30.0


def _esc(value: object) -> str:
    """HTML-escape any value (quotes included) for safe text and attribute embedding."""
    return html.escape(str(value), quote=True)


def _bar_height(value: float, max_val: float) -> int:
    """Scale an error value to a 4-80px bar height, tolerating NaN/inf inputs."""
    if math.isnan(value) or math.isnan(max_val):
        return 4
    if math.isinf(value):
        return 80
    if math.isinf(max_val) or max_val <= 0.0:
        return 4
    return max(4, int((value / max_val) * 80))


def _fmt_sci(value: float, digits: int = 2) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    if value == 0.0:
        return "0"
    return f"{value:.{digits}e}"


def _fmt_snr(snr_db: float) -> str:
    if math.isnan(snr_db):
        return "NaN"
    if math.isinf(snr_db):
        return "∞" if snr_db > 0 else "-∞"
    return f"{snr_db:.1f} dB"


def _snr_status(snr_db: float, is_close: bool = True) -> str:
    """Grade an SNR value as ``pass``/``warn``/``fail``."""
    if math.isnan(snr_db):
        return "fail"
    if not is_close:
        return "fail" if snr_db < _SNR_WARN_DB else "warn"
    if snr_db >= _SNR_PASS_DB:
        return "pass"
    return "warn" if snr_db >= _SNR_WARN_DB else "fail"


def _cos_status(cos: float) -> str:
    if math.isnan(cos):
        return "fail"
    if cos >= 0.99999:
        return "pass"
    return "warn" if cos >= 0.999 else "fail"


def _drift_color(snr_db: float, cos: float) -> str:
    """Map SNR (dB) to an HSL color: red (≤0 dB) → amber → green (≥80 dB / exact)."""
    if math.isnan(snr_db) or math.isnan(cos):
        return "hsl(0 0% 45%)"
    t = 1.0 if math.isinf(snr_db) and snr_db > 0 else max(0.0, min(1.0, snr_db / 80.0))
    if cos < 0.99:
        t = min(t, 0.2)
    hue = int(round(t * 140))
    return f"hsl({hue} 70% 45%)"


_CSS = """
:root{color-scheme:light dark;
--bg:#f5f7fa;--panel:#fff;--panel2:#f1f4f8;--fg:#0f172a;--muted:#536176;--border:#dbe2ea;
--accent:#2563eb;--pass:#047857;--warn:#b45309;--fail:#b91c1c;--pass-bg:#d1fae5;
--warn-bg:#fef3c7;--fail-bg:#fee2e2;--code-bg:#0f172a;--code-fg:#e2e8f0;--bar:#2563eb;
--font:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
--mono:ui-monospace,SFMono-Regular,"Cascadia Mono",Menlo,Consolas,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){
--bg:#0b1020;--panel:#121a2b;--panel2:#18223a;--fg:#e5ecf5;--muted:#9aa8bd;--border:#2a3652;
--accent:#60a5fa;--pass:#34d399;--warn:#fbbf24;--fail:#f87171;--pass-bg:#064e3b;
--warn-bg:#78350f;--fail-bg:#7f1d1d;--code-bg:#060a14;--bar:#60a5fa}}
:root[data-theme=dark]{
--bg:#0b1020;--panel:#121a2b;--panel2:#18223a;--fg:#e5ecf5;--muted:#9aa8bd;--border:#2a3652;
--accent:#60a5fa;--pass:#34d399;--warn:#fbbf24;--fail:#f87171;--pass-bg:#064e3b;
--warn-bg:#78350f;--fail-bg:#7f1d1d;--code-bg:#060a14;--bar:#60a5fa}
.xla-report{font-family:var(--font);background:var(--bg);color:var(--fg);margin:0;
padding:24px;line-height:1.5;-webkit-font-smoothing:antialiased}
.xla-report *{box-sizing:border-box}
.xla-wrap{max-width:1200px;margin:0 auto;background:var(--panel);border:1px solid var(--border);
border-radius:14px;padding:28px}
.xla-head{display:flex;flex-wrap:wrap;gap:12px;justify-content:space-between;align-items:flex-start;
border-bottom:1px solid var(--border);padding-bottom:16px;margin-bottom:20px}
.xla-head h1{margin:0;font-size:1.4rem;letter-spacing:-.01em}
.xla-sub{color:var(--muted);font-size:.85rem;margin-top:4px}
.xla-actions{display:flex;gap:8px;align-items:center}
.xla-badge{display:inline-block;padding:5px 12px;border-radius:999px;font-weight:700;
font-size:.78rem;letter-spacing:.03em}
.s-pass{color:var(--pass)}.s-warn{color:var(--warn)}.s-fail{color:var(--fail)}
.xla-badge.s-pass,.xla-tag.s-pass{background:var(--pass-bg)}
.xla-badge.s-warn,.xla-tag.s-warn{background:var(--warn-bg)}
.xla-badge.s-fail,.xla-tag.s-fail{background:var(--fail-bg)}
.xla-btn{font:inherit;font-size:.8rem;font-weight:600;padding:6px 12px;border-radius:8px;
border:1px solid var(--border);background:var(--panel2);color:var(--fg);cursor:pointer}
.xla-btn:hover{border-color:var(--accent)}
.xla-btn:focus-visible,.xla-input:focus-visible,th button:focus-visible{
outline:2px solid var(--accent);outline-offset:2px}
.xla-btn[aria-pressed=true]{background:var(--accent);color:#fff;border-color:var(--accent)}
.xla-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;
margin-bottom:24px}
.xla-card{background:var(--panel2);border:1px solid var(--border);border-radius:10px;
padding:12px 16px;border-left:4px solid var(--border)}
.xla-card.s-pass{border-left-color:var(--pass)}.xla-card.s-warn{border-left-color:var(--warn)}
.xla-card.s-fail{border-left-color:var(--fail)}
.xla-k{font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:.05em;
color:var(--muted)}
.xla-v{font-family:var(--mono);font-variant-numeric:tabular-nums;font-size:1.25rem;
font-weight:700;margin-top:4px;color:var(--fg)}
.xla-diag{background:var(--panel2);border:1px solid var(--border);border-radius:10px;
padding:12px 16px;margin-bottom:20px}
.xla-diag p{margin:4px 0 0;font-weight:600}
h2.xla-h{font-size:1rem;margin:28px 0 10px}
.xla-chart{background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:12px}
.xla-chart svg{width:100%;height:auto;display:block;max-width:720px}
.xla-chart text{fill:var(--muted);font-family:var(--mono);font-size:11px}
.xla-chart .lbl{fill:var(--fg);font-weight:600}
.xla-chart .grid{stroke:var(--border)}.xla-chart .axis{stroke:var(--muted)}
.xla-chart .bar{fill:var(--bar)}
.xla-code{position:relative}
.xla-code pre{background:var(--code-bg);color:var(--code-fg);padding:16px;border-radius:10px;
overflow-x:auto;font-family:var(--mono);font-size:.82rem;line-height:1.45;margin:0}
.xla-code .xla-btn{position:absolute;top:8px;right:8px}
.xla-heat{display:flex;height:28px;border-radius:6px;overflow:hidden;border:1px solid var(--border)}
.xla-heat a{flex:1 1 0;min-width:2px;display:block}
.xla-heat a:hover,.xla-heat a:focus{outline:2px solid var(--fg);outline-offset:-2px}
.xla-legend{display:flex;justify-content:space-between;font-size:.72rem;color:var(--muted);
font-family:var(--mono);margin-top:4px}
.xla-controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:12px 0}
.xla-input{flex:1;min-width:220px;font:inherit;font-size:.88rem;padding:8px 12px;border-radius:8px;
border:1px solid var(--border);background:var(--panel);color:var(--fg)}
.xla-table-wrap{overflow:auto;max-height:640px;border:1px solid var(--border);border-radius:10px}
table.xla-t{width:100%;border-collapse:collapse;font-size:.82rem}
.xla-t th{position:sticky;top:0;background:var(--panel2);text-align:left;
border-bottom:1px solid var(--border);padding:0;white-space:nowrap;z-index:1}
.xla-t th button{all:unset;cursor:pointer;display:block;padding:9px 10px;font-weight:600;
color:var(--muted);width:100%;box-sizing:border-box}
.xla-t th[aria-sort=ascending] button::after{content:" ▲"}
.xla-t th[aria-sort=descending] button::after{content:" ▼"}
.xla-t td{padding:7px 10px;border-bottom:1px solid var(--border);vertical-align:top}
.xla-t td.num{font-family:var(--mono);font-variant-numeric:tabular-nums;text-align:right;
white-space:nowrap}
.xla-t td.name{font-family:var(--mono);font-weight:600;word-break:break-all}
.xla-t td.diag{color:var(--muted);min-width:220px}
.xla-t tr:hover td,.xla-t tr:target td{background:var(--panel2)}
.xla-tag{display:inline-block;padding:1px 7px;border-radius:5px;font-size:.7rem;font-weight:700}
.xla-list{font-family:var(--mono);font-size:.8rem;margin:6px 0 0 18px;padding:0}
.xla-empty{padding:16px;color:var(--muted);text-align:center}
.xla-foot{margin-top:24px;color:var(--muted);font-size:.75rem}
@media (max-width:640px){.xla-report{padding:8px}.xla-wrap{padding:16px}}
@media print{.xla-report{background:#fff;color:#000;padding:0}
.xla-wrap{border:none;padding:0;max-width:none}
.xla-actions,.xla-controls,.xla-code .xla-btn{display:none}
.xla-table-wrap{max-height:none;overflow:visible}.xla-t th{position:static}
.xla-card,.xla-chart,.xla-diag{break-inside:avoid}
.xla-code pre{background:#f4f4f4;color:#000;white-space:pre-wrap}}
"""

_JS_COMMON = """
(function(){
var root=document.currentScript&&document.currentScript.closest('.xla-report');
if(!root)return;
var tb=root.querySelector('[data-act=theme]');
if(tb){tb.addEventListener('click',function(){
var d=document.documentElement,cur=d.getAttribute('data-theme');
var dark=cur?cur==='dark':window.matchMedia('(prefers-color-scheme: dark)').matches;
d.setAttribute('data-theme',dark?'light':'dark');tb.setAttribute('aria-pressed',String(!dark));});}
root.querySelectorAll('[data-act=copy]').forEach(function(b){b.addEventListener('click',function(){
var t=root.querySelector('#'+b.getAttribute('data-target')).textContent;
var done=function(){b.textContent='Copied ✓';setTimeout(function(){b.textContent='Copy';},1500);};
if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).then(done);}
else{var a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();
try{document.execCommand('copy');done();}catch(e){}document.body.removeChild(a);}});});
var tbody=root.querySelector('tbody[data-rows]');if(!tbody)return;
var q=root.querySelector('[data-act=search]'),filt='all',count=root.querySelector('[data-count]');
function apply(){var s=(q&&q.value||'').toLowerCase(),n=0;
tbody.querySelectorAll('tr').forEach(function(r){
var ok=r.getAttribute('data-name').indexOf(s)>=0&&
(filt==='all'||r.getAttribute('data-status')===filt);
r.hidden=!ok;if(ok)n++;});if(count)count.textContent=n+' shown';}
if(q)q.addEventListener('input',apply);
root.querySelectorAll('[data-filter]').forEach(function(b){b.addEventListener('click',function(){
filt=b.getAttribute('data-filter');
root.querySelectorAll('[data-filter]').forEach(function(x){x.setAttribute('aria-pressed',String(x===b));});
apply();});});
root.querySelectorAll('th[data-col]').forEach(function(th){th.querySelector('button').addEventListener('click',function(){
var col=+th.getAttribute('data-col'),type=th.getAttribute('data-type');
var dir=th.getAttribute('aria-sort')==='ascending'?'descending':'ascending';
root.querySelectorAll('th[data-col]').forEach(function(x){x.removeAttribute('aria-sort');});
th.setAttribute('aria-sort',dir);var m=dir==='ascending'?1:-1;
var rows=Array.prototype.slice.call(tbody.querySelectorAll('tr'));
rows.sort(function(a,b){
var x=a.children[col].getAttribute('data-v'),y=b.children[col].getAttribute('data-v');
if(type==='num'){x=parseFloat(x);y=parseFloat(y);if(isNaN(x))x=-Infinity;if(isNaN(y))y=-Infinity;
return x===y?0:(x<y?-m:m);}return x.localeCompare(y)*m;});
rows.forEach(function(r){tbody.appendChild(r);});});});
apply();})();
"""


def _page(title: str, subtitle: str, badge: tuple[str, str], body: str) -> str:
    """Wrap body markup in a complete, self-contained HTML document."""
    status_cls, status_text = badge
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n"
        '<body class="xla-report" style="margin:0">\n'
        '<main class="xla-wrap">\n<header class="xla-head">\n<div>\n'
        f'<h1>{_esc(title)}</h1>\n<div class="xla-sub">{subtitle}</div>\n</div>\n'
        '<div class="xla-actions">'
        f'<span class="xla-badge s-{status_cls}" role="status">{_esc(status_text)}</span>'
        '<button type="button" class="xla-btn" data-act="theme" aria-pressed="false" '
        'aria-label="Toggle light/dark theme">◐ Theme</button></div>\n</header>\n'
        f"{body}\n"
        '<footer class="xla-foot">Generated by XLAxiom · self-contained offline report</footer>\n'
        f"</main>\n<script>{_JS_COMMON}</script>\n</body>\n</html>\n"
    )


def _card(label: str, value: str, status: str = "") -> str:
    cls = f" s-{status}" if status else ""
    vcls = f" s-{status}" if status in ("warn", "fail") else ""
    return (
        f'<div class="xla-card{cls}"><div class="xla-k">{_esc(label)}</div>'
        f'<div class="xla-v{vcls}">{_esc(value)}</div></div>'
    )


def _nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [i * step for i in range(int(math.ceil(hi / step)) + 1)]


def _percentile_svg(diff_obj: NumericalDiff) -> str:
    """Inline SVG bar chart of absolute-error percentiles with axes; log scale when needed."""
    pts = [
        ("p50", diff_obj.p50_absolute_error),
        ("p90", diff_obj.p90_absolute_error),
        ("p99", diff_obj.p99_absolute_error),
        ("max", diff_obj.max_absolute_error),
    ]
    finite = [v for _, v in pts if math.isfinite(v) and v > 0]
    w, h, left, right, top, bottom = 560, 240, 64, 16, 20, 40
    pw, ph = w - left - right, h - top - bottom
    use_log = bool(finite) and (max(finite) / min(finite) > 100.0 or len(finite) < len(pts))
    use_log = (
        use_log
        and len(finite) >= 1
        and max(finite) / min(finite) > 1.0
        or (bool(finite) and max(finite) / min(finite) > 100.0)
    )
    parts: list[str] = []
    if not finite:
        y_of = None
        ticks: list[tuple[float, str]] = []
    elif use_log:
        lo_e = math.floor(math.log10(min(finite)))
        hi_e = math.ceil(math.log10(max(finite)))
        if hi_e == lo_e:
            hi_e += 1

        def y_of(v: float) -> float:
            return top + ph - (math.log10(v) - lo_e) / (hi_e - lo_e) * ph

        step = max(1, (hi_e - lo_e) // 5)
        ticks = [(10.0**e, f"1e{e}") for e in range(lo_e, hi_e + 1, step)]
    else:
        tvals = _nice_ticks(0.0, max(finite))
        vmax = tvals[-1] if tvals[-1] > 0 else 1.0

        def y_of(v: float) -> float:
            return top + ph - (v / vmax) * ph

        ticks = [(t, _fmt_sci(t, 1)) for t in tvals]

    if y_of is not None:
        for tv, tl in ticks:
            y = y_of(tv)
            parts.append(
                f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}"/>'
                f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{_esc(tl)}</text>'
            )
    slot = pw / len(pts)
    bw = slot * 0.5
    base_y = top + ph
    for i, (label, v) in enumerate(pts):
        x = left + i * slot + (slot - bw) / 2
        cx = x + bw / 2
        if y_of is not None and math.isfinite(v) and v > 0:
            y = max(top, min(base_y, y_of(v)))
        elif math.isinf(v) or math.isnan(v):
            y = top
        else:
            y = base_y - 2
        hgt = max(2.0, base_y - y)
        parts.append(
            f'<rect class="bar" x="{x:.1f}" y="{base_y - hgt:.1f}" width="{bw:.1f}" '
            f'height="{hgt:.1f}" rx="3"><title>{label}: {_esc(_fmt_sci(v, 3))}</title></rect>'
            f'<text class="lbl" x="{cx:.1f}" y="{base_y - hgt - 6:.1f}" text-anchor="middle">'
            f"{_esc(_fmt_sci(v))}</text>"
            f'<text x="{cx:.1f}" y="{base_y + 16}" text-anchor="middle">{label}</text>'
        )
    scale = "log₁₀" if use_log else "linear"
    parts.append(
        f'<line class="axis" x1="{left}" x2="{left}" y1="{top}" y2="{base_y}"/>'
        f'<line class="axis" x1="{left}" x2="{w - right}" y1="{base_y}" y2="{base_y}"/>'
        f'<text x="14" y="{top + ph / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top + ph / 2:.0f})">|error| ({scale})</text>'
        f'<text x="{left + pw / 2:.0f}" y="{h - 6}" text-anchor="middle">percentile</text>'
    )
    desc = ", ".join(f"{lbl} {_fmt_sci(v)}" for lbl, v in pts)
    return (
        f'<figure class="xla-chart" style="margin:0"><svg viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="Absolute error percentiles ({scale} scale): {_esc(desc)}">'
        f"{''.join(parts)}</svg></figure>"
    )


def generate_visualizer_html(
    diff_obj: NumericalDiff,
    *,
    title: str = "XLAxiom Tensor Diff Visualizer",
) -> str:
    """Generate a self-contained, responsive HTML dashboard for visualizing numerical discrepancies.

    Parameters
    ----------
    diff_obj : NumericalDiff
        The comparison diff object to visualize.
    title : str, optional
        Custom title for the dashboard header.

    Returns
    -------
    str
        Complete HTML string with embedded SVG visualizations and CSS.
    """
    status = "pass" if diff_obj.is_close else "fail"
    status_text = "PASSED" if diff_obj.is_close else "DISCREPANCY DETECTED"
    snr_str = (
        "∞ (exact)"
        if math.isinf(diff_obj.snr_db) and diff_obj.snr_db > 0
        else _fmt_snr(diff_obj.snr_db)
    )
    mism_status = (
        "pass"
        if diff_obj.mismatched_elements == 0
        else ("warn" if diff_obj.mismatch_percentage < 1.0 else "fail")
    )
    hazards = diff_obj.nan_mismatches + diff_obj.inf_mismatches + diff_obj.sign_flips
    cards = "".join(
        [
            _card("Max Absolute Error", _fmt_sci(diff_obj.max_absolute_error, 3), status),
            _card("Max rel error", _fmt_sci(diff_obj.max_relative_error, 3), status),
            _card(
                "Signal-to-Noise Ratio",
                snr_str,
                _snr_status(diff_obj.snr_db, diff_obj.is_close),
            ),
            _card(
                "Cosine similarity",
                "NaN"
                if math.isnan(diff_obj.cosine_similarity)
                else f"{diff_obj.cosine_similarity:.6f}",
                _cos_status(diff_obj.cosine_similarity),
            ),
            _card(
                "Mismatched",
                f"{diff_obj.mismatched_elements:,} / {diff_obj.total_elements:,} "
                f"({diff_obj.mismatch_percentage:.2f}%)",
                mism_status,
            ),
            _card("RMS error", _fmt_sci(diff_obj.rms_error, 3)),
            _card("Mean abs error", _fmt_sci(diff_obj.mean_absolute_error, 3)),
            _card(
                "NaN / Inf / sign flips",
                f"{diff_obj.nan_mismatches} / {diff_obj.inf_mismatches} / {diff_obj.sign_flips}",
                "fail" if hazards else "pass",
            ),
        ]
    )
    subtitle = (
        f"Shape {_esc(diff_obj.shape_a)} vs {_esc(diff_obj.shape_b)} · "
        f"dtype {_esc(diff_obj.dtype_a)} vs {_esc(diff_obj.dtype_b)}"
    )
    body = (
        f'<section class="xla-diag" aria-label="Root-cause diagnosis">'
        f'<div class="xla-k">Root-cause diagnosis</div><p>{_esc(diff_obj.diagnosis)}</p></section>'
        f'<section class="xla-grid" aria-label="Key metrics">{cards}</section>'
        f'<h2 class="xla-h">Absolute error percentiles</h2>{_percentile_svg(diff_obj)}'
        f'<h2 class="xla-h">Standalone Minimal Reproduction Script</h2>'
        f'<div class="xla-code"><button type="button" class="xla-btn" data-act="copy" '
        f'data-target="xla-repro" aria-label="Copy reproduction script to clipboard">Copy</button>'
        f'<pre><code id="xla-repro">{_esc(diff_obj.repro_snippet)}</code></pre></div>'
    )
    return _page(title, subtitle, (status, status_text), body)


def _num_attr(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "1e308" if value > 0 else "-1e308"
    return repr(float(value))


def generate_checkpoint_html(
    report: CheckpointParityReport,
    *,
    title: str = "XLAxiom Checkpoint Parity Dashboard",
) -> str:
    """Generate a self-contained, responsive HTML dashboard for checkpoint weight comparison.

    Parameters
    ----------
    report : CheckpointParityReport
        The checkpoint parity audit report.
    title : str, optional
        Custom header title for the dashboard.

    Returns
    -------
    str
        Complete HTML string with embedded search, filtering, and CSS.
    """
    total = report.total_weights
    matched = report.matched_weights
    regressed = report.regressed_weights
    match_pct = (matched / total * 100.0) if total > 0 else 100.0
    status = "pass" if report.is_identical else "fail"
    status_text = "PASSED" if report.is_identical else "WEIGHT DIVERGENCE DETECTED"

    min_snr = float("inf")
    worst_cos = 1.0
    for _, d in report.weight_diffs:
        if not math.isnan(d.snr_db) and d.snr_db < min_snr:
            min_snr = d.snr_db
        if not math.isnan(d.cosine_similarity) and d.cosine_similarity < worst_cos:
            worst_cos = d.cosine_similarity

    cards = "".join(
        [
            _card("Total weights", f"{total:,}"),
            _card("Parity rate", f"{match_pct:.1f}%", status),
            _card("Regressed", f"{regressed:,}", "fail" if regressed else "pass"),
            _card("Minimum SNR", _fmt_snr(min_snr), _snr_status(min_snr)),
            _card("Worst cosine", f"{worst_cos:.6f}", _cos_status(worst_cos)),
            _card(
                "Missing / extra keys",
                f"{len(report.missing_keys)} / {len(report.extra_keys)}",
                "warn" if (report.missing_keys or report.extra_keys) else "pass",
            ),
        ]
    )

    heat: list[str] = []
    rows: list[str] = []
    for idx, (name, d) in enumerate(report.weight_diffs):
        row_id = f"w{idx}"
        tag = "matched" if d.is_close else "diverged"
        grade = _snr_status(d.snr_db, d.is_close)
        cos_txt = "NaN" if math.isnan(d.cosine_similarity) else f"{d.cosine_similarity:.6f}"
        heat.append(
            f'<a href="#{row_id}" style="background:{_drift_color(d.snr_db, d.cosine_similarity)}" '
            f'title="{_esc(name)} · SNR {_esc(_fmt_snr(d.snr_db))} · cos {cos_txt}" '
            f'aria-label="{_esc(name)}: SNR {_esc(_fmt_snr(d.snr_db))}, cosine {cos_txt}"></a>'
        )
        numel = 1
        for s in d.shape_a:
            numel *= int(s)
        rows.append(
            f'<tr id="{row_id}" data-status="{tag}" data-name="{_esc(name.lower())}">'
            f'<td class="name" data-v="{_esc(name)}">{_esc(name)}</td>'
            f'<td data-v="{tag}"><span class="xla-tag s-{grade}">{tag.upper()}</span></td>'
            f'<td class="num" data-v="{numel}">{_esc(d.shape_a)}</td>'
            f'<td data-v="{_esc(d.dtype_a)}">{_esc(d.dtype_a)}</td>'
            f'<td class="num" data-v="{_num_attr(d.max_absolute_error)}">'
            f"{_fmt_sci(d.max_absolute_error)}</td>"
            f'<td class="num" data-v="{_num_attr(d.max_relative_error)}">'
            f"{_fmt_sci(d.max_relative_error)}</td>"
            f'<td class="num s-{grade}" data-v="{_num_attr(d.snr_db)}">{_fmt_snr(d.snr_db)}</td>'
            f'<td class="num" data-v="{_num_attr(d.cosine_similarity)}">{cos_txt}</td>'
            f'<td class="diag" data-v="{_esc(d.diagnosis)}">{_esc(d.diagnosis)}</td></tr>'
        )

    heat_html = ""
    if heat:
        heat_html = (
            '<h2 class="xla-h">Per-layer drift (SNR dB, checkpoint order)</h2>'
            f'<nav class="xla-heat" aria-label="Per-layer drift heatmap; select a cell to jump '
            f'to its row">{"".join(heat)}</nav>'
            '<div class="xla-legend" aria-hidden="true"><span>≤0 dB / cos&lt;0.99</span>'
            "<span>40 dB</span><span>≥80 dB / exact</span></div>"
        )

    keys_html = ""
    for label, keys in (
        ("Missing weights in candidate", report.missing_keys),
        ("Extra weights in candidate", report.extra_keys),
    ):
        if keys:
            items = "".join(f"<li>{_esc(k)}</li>" for k in keys[:25])
            more = f"<li>… and {len(keys) - 25} more</li>" if len(keys) > 25 else ""
            keys_html += (
                f'<section class="xla-card s-warn" style="margin-top:12px">'
                f'<div class="xla-k">{_esc(label)} ({len(keys)})</div>'
                f'<ul class="xla-list">{items}{more}</ul></section>'
            )

    cols = [
        ("Layer", "str"),
        ("Status", "str"),
        ("Shape", "num"),
        ("Dtype", "str"),
        ("Max abs", "num"),
        ("Max rel", "num"),
        ("SNR", "num"),
        ("Cosine", "num"),
        ("Diagnosis", "str"),
    ]
    head = "".join(
        f'<th scope="col" data-col="{i}" data-type="{t}"><button type="button" '
        f'aria-label="Sort by {c}">{c}</button></th>'
        for i, (c, t) in enumerate(cols)
    )
    rows_html = "".join(rows) or (
        '<tr data-status="none" data-name=""><td colspan="9" class="xla-empty">'
        "No comparable weights.</td></tr>"
    )
    body = (
        f'<section class="xla-grid" aria-label="Key metrics">{cards}</section>'
        f"{heat_html}{keys_html}"
        '<h2 class="xla-h">Layers</h2>'
        '<div class="xla-controls" role="search">'
        '<input type="search" class="xla-input" data-act="search" '
        'placeholder="Filter layers by name (e.g. attn, mlp, down_proj)…" '
        'aria-label="Filter layers by name">'
        f'<button type="button" class="xla-btn" data-filter="all" aria-pressed="true">'
        f"All ({total})</button>"
        f'<button type="button" class="xla-btn" data-filter="diverged" aria-pressed="false">'
        f"Diverged ({regressed})</button>"
        f'<button type="button" class="xla-btn" data-filter="matched" aria-pressed="false">'
        f"Matched ({matched})</button>"
        '<span class="xla-sub" data-count aria-live="polite"></span></div>'
        '<div class="xla-table-wrap"><table class="xla-t">'
        f'<caption class="xla-sub" style="text-align:left;padding:6px 10px">Per-weight parity '
        f"metrics; click a column header to sort.</caption><thead><tr>{head}</tr></thead>"
        f"<tbody data-rows>{rows_html}</tbody></table></div>"
    )
    return _page(
        title, "Offline forensic checkpoint parity inspection", (status, status_text), body
    )
