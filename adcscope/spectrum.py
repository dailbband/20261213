"""스트리밍 Welch 스펙트럼과 ADC 동적 성능 지표(SNR/THD/SINAD/SFDR/ENOB).

파일 전체를 한 번에 FFT 하지 않고, nfft 길이 세그먼트를 50% 겹쳐 가며
|X|^2 를 누적 평균한다. 글리치 구간과 겹치는 세그먼트를 제외한 "clean"
스펙트럼을 함께 계산해, 글리치가 노이즈 플로어/ENOB 에 미치는 영향을 비교한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import get_window

from .io import AdcDump


@dataclass
class Spectrum:
    freqs: np.ndarray = field(repr=False)
    power: np.ndarray = field(repr=False)   # 빈(bin)별 전력 [code^2], 단측
    nfft: int = 0
    n_segments: int = 0
    n_skipped: int = 0
    lobe: int = 6                            # 창 함수 메인로브 반폭 [bin]


def _segment_starts(n: int, nfft: int, max_segments: int | None) -> np.ndarray:
    hop = nfft // 2
    starts = np.arange(0, n - nfft + 1, hop)
    if max_segments and starts.size > max_segments:
        pick = np.linspace(0, starts.size - 1, max_segments).round().astype(int)
        starts = starts[np.unique(pick)]
    return starts


def welch(
    dump: AdcDump,
    nfft: int = 1 << 16,
    exclude: list[tuple[int, int]] | None = None,
    max_segments: int | None = 512,
    window: str = "blackmanharris",
) -> Spectrum:
    n = len(dump)
    if n < nfft:
        nfft = 1 << int(np.floor(np.log2(n)))
    w = get_window(window, nfft)
    norm = 2.0 / (nfft * np.sum(w**2))  # |X|^2 -> 단측 전력 [code^2]
    starts = _segment_starts(n, nfft, max_segments)

    ex_s = ex_e = None
    if exclude:
        iv = sorted(exclude)
        ex_s = np.array([s for s, _ in iv])
        ex_e = np.maximum.accumulate(np.array([e for _, e in iv]))

    acc = np.zeros(nfft // 2 + 1)
    used = skipped = 0
    for s in starts:
        e = s + nfft
        if ex_s is not None:
            # [s, e) 와 겹치는 제외 구간이 있는지: 시작이 e 이전인 구간 중 끝이 s 이후
            k = np.searchsorted(ex_s, e) - 1
            if k >= 0 and ex_e[k] > s:
                skipped += 1
                continue
        seg = dump.read(s, e)
        seg = seg - seg.mean()
        X = np.fft.rfft(seg * w)
        acc += (X.real**2 + X.imag**2)
        used += 1

    power = acc * norm / max(used, 1)
    power[0] /= 2.0  # DC 빈은 단측 보정 불필요
    freqs = np.fft.rfftfreq(nfft, d=1.0 / dump.meta.fs)
    lobe = 6 if window == "blackmanharris" else 3
    return Spectrum(freqs, power, nfft, used, skipped, lobe)


def _band(i: int, lobe: int, size: int) -> slice:
    return slice(max(0, i - lobe), min(size, i + lobe + 1))


def _alias(f: float, fs: float) -> float:
    f = f % fs
    return fs - f if f > fs / 2 else f


def tone_metrics(sp: Spectrum, fs: float, full_scale_amp: float, n_harm: int = 5,
                 dc_bins: int = 8) -> dict:
    """가장 큰 톤을 기본파로 보고 IEEE 1241 스타일 지표를 계산한다."""
    P = sp.power.copy()
    size = P.size
    df = fs / sp.nfft
    lobe = sp.lobe
    used = np.zeros(size, dtype=bool)
    used[:dc_bins] = True

    search = P.copy()
    search[used] = 0
    k0 = int(np.argmax(search))
    sig_band = _band(k0, lobe, size)
    p_sig = float(P[sig_band].sum())
    f0 = float(np.sum(sp.freqs[sig_band] * P[sig_band]) / max(p_sig, 1e-30))
    used[sig_band] = True

    harmonics = []
    p_harm = 0.0
    for h in range(2, n_harm + 2):
        fh = _alias(h * f0, fs)
        kh = int(round(fh / df))
        # 주변에서 실제 피크를 다시 잡는다(주파수 오차 보정)
        lo, hi = max(0, kh - 2), min(size, kh + 3)
        kh = lo + int(np.argmax(P[lo:hi]))
        band = _band(kh, lobe, size)
        if used[band].any():
            continue
        ph = float(P[band].sum())
        used[band] = True
        p_harm += ph
        harmonics.append({"order": h, "freq_hz": round(fh, 2),
                          "dbc": round(10 * np.log10(max(ph, 1e-30) / p_sig), 2)})

    p_noise = float(P[~used].sum())
    # 노이즈는 제외한 빈 수만큼 비어 있으므로, 사용된 빈 비율로 보정
    n_free = int((~used).sum())
    p_noise_total = p_noise * (size - dc_bins) / max(n_free, 1)

    # SFDR: 기본파를 뺀 나머지에서 가장 큰 스퍼(로브 합)
    rest = P.copy()
    rest[:dc_bins] = 0
    rest[sig_band] = 0
    ks = int(np.argmax(rest))
    p_spur = float(P[_band(ks, lobe, size)].sum())

    db = lambda r: float(10 * np.log10(max(r, 1e-30)))  # noqa: E731
    snr = db(p_sig / p_noise_total)
    sinad = db(p_sig / (p_noise_total + p_harm))
    thd = db(p_harm / p_sig) if p_harm > 0 else float("-inf")
    sig_dbfs = db(p_sig / (full_scale_amp**2 / 2))
    enob = (sinad - 1.76) / 6.02
    return {
        "fundamental_hz": round(f0, 3),
        "signal_dbfs": round(sig_dbfs, 2),
        "snr_db": round(snr, 2),
        "thd_dbc": round(thd, 2),
        "sinad_db": round(sinad, 2),
        "sfdr_dbc": round(db(p_sig / p_spur), 2),
        "sfdr_freq_hz": round(float(sp.freqs[ks]), 2),
        "enob_bits": round(enob, 2),
        "enob_fs_bits": round((sinad - 1.76 - sig_dbfs) / 6.02, 2),
        "noise_floor_dbfs_per_bin": round(db(np.median(P[~used]) / (full_scale_amp**2 / 2)), 2),
        "harmonics": harmonics,
        "nfft": sp.nfft,
        "segments_used": sp.n_segments,
        "segments_skipped": sp.n_skipped,
    }
