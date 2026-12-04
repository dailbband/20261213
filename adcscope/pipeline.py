"""분석 파이프라인: 탐지 → 스펙트럼 → 로그 → 상관 → 그래프 → 리포트."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import plots
from .correlate import correlate, event_times
from .evaluate import evaluate, load_truth
from .glitch import GlitchConfig, detect
from .io import AdcDump, DumpMeta
from .logparse import find_bursts, parse_log
from .report import write_html, write_markdown
from .spectrum import tone_metrics, welch


def analyze(bin_path: str | Path, meta: DumpMeta, out_dir: str | Path,
            log_path: str | Path | None = None, truth_path: str | Path | None = None,
            cfg: GlitchConfig | None = None, nfft: int = 1 << 15,
            max_segments: int | None = 512, log_window_ms: tuple[float, float] = (5.0, 1.0),
            progress=None) -> dict:
    cfg = cfg or GlitchConfig()
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    timings = {}
    t_all = time.perf_counter()

    dump = AdcDump(bin_path, meta)
    t = time.perf_counter()
    det = detect(dump, cfg, progress=progress)
    timings["detect_s"] = time.perf_counter() - t

    t = time.perf_counter()
    sp_raw = welch(dump, nfft=nfft, max_segments=max_segments)
    m_raw = tone_metrics(sp_raw, meta.fs, meta.full_scale_amp)
    guard = nfft // 64
    excl = [(e.start - guard, e.end + guard) for e in det.events]
    sp_clean = welch(dump, nfft=nfft, exclude=excl, max_segments=max_segments) if excl else sp_raw
    m_clean = tone_metrics(sp_clean, meta.fs, meta.full_scale_amp) if sp_clean.n_segments else None
    timings["spectrum_s"] = time.perf_counter() - t

    summary: dict = {
        "input": {
            "file": str(bin_path), "bytes": dump.path.stat().st_size,
            "trailing_bytes_ignored": dump.trailing_bytes,
            "samples": len(dump), "duration_s": round(dump.duration, 6),
            "meta": asdict(meta),
        },
        "signal": {
            "dc_mean_code": round(det.dc_mean, 3), "rms_code": round(det.rms, 3),
            "noise_sigma_code": round(det.sigma_est, 3),
            "code_min_seen": det.code_min_seen, "code_max_seen": det.code_max_seen,
        },
        "glitch_config": {**asdict(cfg), "method_used": det.method, "spike_k_used": det.spike_k,
                          "auto_dominant_hz": det.dominant_hz},
        "glitches": {
            "total": len(det.events),
            "by_kind": {k: sum(e.kind == k for e in det.events) for k in ("SPIKE", "SATURATION", "STUCK")},
            "flagged_samples": det.flagged_samples,
            "flagged_ratio_ppm": round(det.flagged_samples / len(dump) * 1e6, 2),
            "rate_per_s": round(len(det.events) / dump.duration, 3),
        },
        "spectrum": {"raw": m_raw, "clean": m_clean},
        "warnings": list(det.warnings),
    }

    figs = {
        "overview": plots.overview(dump, det, out / "figures" / "overview.png"),
        "glitches": plots.glitch_zoom(dump, det, out / "figures" / "glitch_zoom.png"),
        "spectrum": plots.spectrum_plot(sp_raw, sp_clean if excl else None, meta.full_scale_amp,
                                        m_raw, m_clean, out / "figures" / "spectrum.png"),
    }

    per_event = [None] * len(det.events)
    if log_path:
        t = time.perf_counter()
        log = parse_log(log_path)
        timings["log_parse_s"] = time.perf_counter() - t
        t0 = meta.start_dt.timestamp() if meta.start_dt else (log.first_ts or 0.0)
        span = (log.first_ts or t0, log.last_ts or t0)
        edges, counts, bursts = find_bursts(log.err_times, span[0], span[1])
        summary["log"] = {
            "file": str(log_path), "lines": log.total_lines, "parsed": log.parsed,
            "malformed": log.malformed,
            "malformed_examples": [{"line": n, "text": s} for n, s in log.malformed_examples],
            "out_of_order": log.out_of_order,
            "by_level": dict(log.by_level.most_common()),
            "errors_by_type": dict(log.by_type.most_common()),
            "errors_by_source_type": dict(log.by_source_type.most_common()),
            "bursts": bursts,
        }
        gt = np.empty(0)
        if meta.start_dt is not None:
            gt = event_times(det.events, meta)
            corr = correlate(det.events, meta, log, len(dump),
                             before=log_window_ms[0] / 1e3, after=log_window_ms[1] / 1e3)
            per_event = corr.pop("per_event")
            summary["correlation"] = corr
        figs["log"] = plots.log_timeline(edges, counts, bursts, gt, t0,
                                         (t0, t0 + dump.duration), out / "figures" / "log_timeline.png")

    if truth_path:
        summary["evaluation"] = evaluate(det.events, load_truth(truth_path), tol=cfg.merge_gap)

    # 이벤트 CSV
    with open(out / "events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "start_index", "end_index", "length", "start_s", "abs_time",
                    "peak_dev_code", "log_source", "log_type", "log_lag_ms"])
        for i, (ev, m) in enumerate(zip(det.events, per_event, strict=True), 1):
            at = meta.index_to_time(ev.start)
            w.writerow([i, ev.kind, ev.start, ev.end, ev.length, f"{ev.start / meta.fs:.6f}",
                        at.isoformat(timespec="microseconds") if at else "",
                        f"{ev.peak_dev:.1f}",
                        m["log_source"] if m else "", m["log_type"] if m else "",
                        m["lag_ms"] if m else ""])

    dump.close()
    timings["total_s"] = time.perf_counter() - t_all
    summary["performance"] = {k: round(v, 3) for k, v in timings.items()}
    # 처리량은 그래프 렌더링을 뺀 순수 분석 시간(탐지+스펙트럼) 기준
    core = timings["detect_s"] + timings["spectrum_s"]
    summary["performance"]["throughput_msps"] = round(len(dump) / core / 1e6, 2)
    summary["outputs"] = {k: str(v.relative_to(out)) for k, v in figs.items() if v}

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    write_markdown(summary, out / "report.md")
    write_html(summary, out, out / "report.html")
    return summary
