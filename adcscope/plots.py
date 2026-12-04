"""결과 그래프(PNG). 어떤 OS·CI 에서도 글꼴 문제가 없도록 그래프 라벨은 영어로 쓴다."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .glitch import DetectionResult  # noqa: E402
from .io import AdcDump  # noqa: E402
from .spectrum import Spectrum  # noqa: E402

COLORS = {"SPIKE": "#d62728", "SATURATION": "#9467bd", "STUCK": "#ff7f0e"}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
})


def overview(dump: AdcDump, det: DetectionResult, path: Path) -> Path:
    fs = dump.meta.fs
    t = (np.arange(det.env_min.size) * det.env_bin) / fs
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.fill_between(t, det.env_min, det.env_max, color="#1f77b4", alpha=0.55, lw=0,
                    label="min/max envelope")
    for kind, c in COLORS.items():
        xs = [e.start / fs for e in det.events if e.kind == kind]
        if xs:
            ax.vlines(xs, dump.meta.code_min, dump.meta.code_max, colors=c, lw=0.8, alpha=0.8,
                      label=f"{kind} ({len(xs)})")
    ax.set_xlim(0, len(dump) / fs)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("ADC code")
    ax.set_title(f"Capture overview - {len(dump):,} samples @ {fs/1e6:g} MS/s, "
                 f"{len(det.events)} glitch events")
    ax.legend(loc="upper right", ncol=4, fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def glitch_zoom(dump: AdcDump, det: DetectionResult, path: Path, max_events: int = 6,
                context: int = 400) -> Path | None:
    if not det.events:
        return None
    # 종류별로 고르게, 그다음 편차가 큰 순서로 보여준다.
    picked = []
    by_kind = {k: sorted([e for e in det.events if e.kind == k], key=lambda e: -e.peak_dev)
               for k in COLORS}
    while len(picked) < max_events and any(by_kind.values()):
        for k in COLORS:
            if by_kind[k] and len(picked) < max_events:
                picked.append(by_kind[k].pop(0))
    picked.sort(key=lambda e: e.start)
    fs = dump.meta.fs
    cols = 3
    rows = -(-len(picked) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.6 * rows), squeeze=False)
    for ax, ev in zip(axes.flat, picked, strict=False):
        s, e = max(0, ev.start - context), min(len(dump), ev.end + context)
        y = dump.read(s, e)
        tt = (np.arange(s, e) - ev.start) / fs * 1e3
        ax.plot(tt, y, lw=0.8, color="#1f77b4")
        ax.axvspan(0, ev.length / fs * 1e3, color=COLORS[ev.kind], alpha=0.25)
        ax.set_title(f"{ev.kind} @ {ev.start / fs:.6f} s  ({ev.length} samp)", fontsize=8.5)
        ax.set_xlabel("ms from event start")
    for ax in axes.flat[len(picked):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def spectrum_plot(raw: Spectrum, clean: Spectrum | None, full_scale_amp: float,
                  metrics_raw: dict, metrics_clean: dict | None, path: Path) -> Path:
    ref = full_scale_amp**2 / 2
    fig, ax = plt.subplots(figsize=(11, 3.8))
    f = raw.freqs / 1e3
    ax.plot(f, 10 * np.log10(raw.power / ref + 1e-20), lw=0.7, color="#d62728", alpha=0.85,
            label=f"raw (ENOB {metrics_raw['enob_bits']:.2f} b, SINAD {metrics_raw['sinad_db']:.1f} dB)")
    if clean is not None and clean.n_segments:
        ax.plot(clean.freqs / 1e3, 10 * np.log10(clean.power / ref + 1e-20), lw=0.7,
                color="#1f77b4", label=(f"glitch-free segments (ENOB {metrics_clean['enob_bits']:.2f} b, "
                                        f"SINAD {metrics_clean['sinad_db']:.1f} dB)"))
        for h in metrics_clean["harmonics"][:2]:
            y = metrics_clean["signal_dbfs"] + h["dbc"]
            ax.annotate(f"H{h['order']}\n{h['dbc']:.0f} dBc", (h["freq_hz"] / 1e3, y + 3),
                        fontsize=7.5, ha="center", va="bottom", color="#1f4e79")
    ax.set_xscale("log")
    ax.set_xlim(max(f[1], 0.05), f[-1])
    ax.set_ylim(-150, 5)
    ax.set_xlabel("frequency [kHz]")
    ax.set_ylabel("power [dBFS / bin]")
    ax.set_title(f"Welch spectrum (Blackman-Harris, NFFT={raw.nfft:,}) - "
                 f"fundamental {metrics_raw['fundamental_hz']:.1f} Hz")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def log_timeline(edges: np.ndarray, counts: np.ndarray, bursts: list[dict], glitch_t: np.ndarray,
                 t_ref: float, rec_span: tuple[float, float], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 2.8))
    centers = (edges[:-1] + edges[1:]) / 2 - t_ref
    ax.bar(centers, counts, width=(edges[1] - edges[0]) * 0.9, color="#7f7f7f", label="ERR lines / bin")
    for b in bursts:
        ax.axvspan(b["start"] - t_ref, b["end"] - t_ref, color="#ffbf00", alpha=0.35)
    ax.axvspan(rec_span[0] - t_ref, rec_span[1] - t_ref, color="#1f77b4", alpha=0.06,
               label="ADC capture window")
    if glitch_t.size:
        ax.plot(glitch_t - t_ref, np.full(glitch_t.size, -0.6), "|", color="#d62728", ms=10,
                label="glitch events")
    ax.set_xlabel("time from capture start [s]")
    ax.set_ylabel("count")
    ax.set_title("Communication error log timeline (shaded = detected burst)")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
