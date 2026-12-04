"""글리치(이상치) 탐지.

세 종류의 이상 구간을 샘플 단위 플래그로 찾은 뒤, 가까운 플래그끼리 묶어
이벤트 목록으로 만든다.

* SPIKE      : 고역 잔차가 잡음 σ(MAD 기반)의 k 배를 넘는 샘플
               - method="median"(v1) : 원신호 - 메디안 필터. 기울기가 큰 구간에서
                 스파이크가 최대 기울기만큼 깎여 작은 스파이크를 놓친다.
               - method="hp"(v2) : 2차 차분 → 메디안 기준선 제거. 기울기에는 강하지만
                 2~3 샘플 폭 스파이크는 진폭이 절반으로 보인다.
               - method="lmed"(v3, 기본) : 이웃 8개 샘플을 강건한 국소 기울기로 현재
                 위치에 외삽한 예측값들의 메디안을 기준선으로 쓴다. 기울기에 무관하고
                 폭 3 샘플 이하 스파이크를 온전히 잡는다.
* SATURATION : ADC 레일(최소/최대 코드)에 연속으로 붙은 구간
* STUCK      : 같은 코드가 일정 길이 이상 반복되는 구간(데이터 정지·DMA 누락)

청크 경계에서 메디안 필터나 런 길이 검사가 끊기지 않도록, 청크마다 앞뒤
`pad` 샘플을 같이 읽어 계산하고 core 구간의 플래그만 사용한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import median_filter

from .io import AdcDump

KINDS = ("SATURATION", "STUCK", "SPIKE")  # 우선순위 순서


@dataclass
class GlitchConfig:
    chunk: int = 1 << 20          # 한 번에 처리할 샘플 수
    pad: int = 4096               # 청크 앞뒤 여유 샘플 수
    method: str = "auto"          # "auto" / "lmed"(v3) / "hp"(v2) / "median"(v1)
    auto_hp_ratio: float = 1 / 200  # auto: 주 신호가 fs × 이 값보다 높으면 hp 사용
    median_kernel: int = 9        # 기준선 추정용 메디안 필터 길이(홀수)
    spike_k: float = 8.0          # 스파이크 임계값 = k × 잔차의 강건 σ
    spike_min_abs: float = 16.0   # 임계값 하한 [code]
    stuck_min_run: int = 32       # 같은 코드가 이만큼 반복되면 STUCK
    sat_min_run: int = 2          # 레일에 이만큼 붙어 있으면 SATURATION
    merge_gap: int = 64           # 이 간격 이내의 플래그는 한 이벤트로 병합
    envelope_bins: int = 4000     # 개요 그래프용 min/max 포락선 구간 수
    max_flag_ratio: float = 0.005  # 청크의 0.5% 이상이 SPIKE 면 "탐지기 부적합" 경고


@dataclass
class GlitchEvent:
    start: int          # 시작 샘플 인덱스
    end: int            # 끝 샘플 인덱스(미포함)
    kind: str           # SATURATION / STUCK / SPIKE
    peak_dev: float     # 추정 최대 편차 [code] (SPIKE 일 때 의미 있음)

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class DetectionResult:
    events: list[GlitchEvent]
    n_samples: int
    sigma_est: float                     # 청크별 강건 σ 의 중앙값 [code]
    dc_mean: float
    rms: float
    code_min_seen: int
    code_max_seen: int
    env_min: np.ndarray = field(repr=False)
    env_max: np.ndarray = field(repr=False)
    env_bin: int = 1
    flagged_samples: int = 0
    warnings: list[str] = field(default_factory=list)
    method: str = ""                     # 실제 사용한 스파이크 잔차 방식
    spike_k: float = 0.0
    dominant_hz: float | None = None     # auto 모드에서 추정한 주 신호 주파수


def _run_mask(cond: np.ndarray, min_run: int) -> np.ndarray:
    """cond 가 True 로 min_run 이상 연속된 샘플만 True 인 마스크."""
    out = np.zeros_like(cond, dtype=bool)
    if not cond.any():
        return out
    padded = np.concatenate(([False], cond, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = edges[0::2], edges[1::2]
    keep = (ends - starts) >= min_run
    if not keep.any():
        return out
    # 노이즈가 있는 신호에는 짧은 런이 수십만 개라 파이썬 루프 대신 누적합으로 채운다.
    delta = np.zeros(cond.size + 1, dtype=np.int32)
    np.add.at(delta, starts[keep], 1)
    np.add.at(delta, ends[keep], -1)
    return np.cumsum(delta[:-1]) > 0


def _stuck_mask(x: np.ndarray, min_run: int) -> np.ndarray:
    """같은 값이 min_run 샘플 이상 이어지는 구간."""
    if x.size < 2:
        return np.zeros(x.shape, dtype=bool)
    same = np.diff(x) == 0            # same[i] : x[i] == x[i+1]
    run = _run_mask(same, min_run - 1)  # 차분 L-1 개 == 샘플 L 개
    out = np.zeros(x.shape, dtype=bool)
    out[:-1] |= run
    out[1:] |= run
    return out


def robust_sigma(r: np.ndarray) -> float:
    med = np.median(r)
    return float(1.4826 * np.median(np.abs(r - med)))


def noise_sigma(x: np.ndarray) -> float:
    """2차 차분 기반 잡음 σ 추정.

    메디안 필터 잔차의 MAD 로 σ 를 구하면, 기울기가 큰 구간(예: 1 kHz 사인은
    샘플당 ~11 code 변화)에서 메디안 필터가 단조 수열을 그대로 보존해 잔차가
    대부분 0 이 되고 σ 가 0 으로 추정된다(개발 중 실제로 겪은 버그).
    2차 차분 x[i-1]-2x[i]+x[i+1] 은 저주파 신호 성분을 거의 지우고
    백색 잡음만 √6 배로 남기므로 신호 기울기와 무관하게 σ 를 얻을 수 있다.
    """
    if x.size < 3:
        return 0.0
    return robust_sigma(np.diff(x, 2)) / np.sqrt(6.0)


_NET8 = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
         (0, 4), (1, 5), (2, 6), (3, 7), (2, 4), (3, 5), (1, 2), (3, 4), (5, 6)]


def local_linear_median(x: np.ndarray, half: int = 4) -> np.ndarray:
    """국소 선형 예측 메디안 기준선.

    1) 1차 차분의 메디안으로 각 위치의 기울기 s 를 강건하게 추정하고
    2) 이웃 x[i+o] (o = ±1..±half) 를 x[i+o] - o·s[i] 로 i 위치에 외삽한 뒤
    3) 그 2·half 개 예측값의 메디안을 기준선으로 쓴다.
    중심 샘플 자신은 예측에 쓰지 않으므로 스파이크가 기준선에 섞이지 않는다.
    """
    n = x.size
    if n < 2 * half + 2:
        return median_filter(x, size=3, mode="nearest")
    d1 = np.diff(x)
    s = median_filter(d1, size=2 * half + 1, mode="nearest")
    s = np.concatenate((s[:1], 0.5 * (s[:-1] + s[1:]), s[-1:]))  # 샘플 위치로 정렬
    xp = np.pad(x, half, mode="edge")
    v = [xp[half + o:half + o + n] - o * s for o in [*range(-half, 0), *range(1, half + 1)]]
    if half == 4:
        # 8개 값의 메디안: np.median(axis=0) 대신 Batcher 정렬 네트워크(비교기 19개)로
        # 원소별 min/max 만 써서 계산 → 결과 동일, 약 2배 빠름
        for a, b in _NET8:
            lo = np.minimum(v[a], v[b])
            v[b] = np.maximum(v[a], v[b])
            v[a] = lo
        return 0.5 * (v[3] + v[4])
    return np.median(np.stack(v), axis=0)


def spike_residual(x: np.ndarray, cfg: GlitchConfig) -> tuple[np.ndarray, float]:
    """(|잔차|를 code 단위 편차로 환산한 값, 잔차 기준 임계값 계산용 σ) 반환."""
    if cfg.method == "median":
        r = x - median_filter(x, size=cfg.median_kernel, mode="nearest")
        return np.abs(r), noise_sigma(x)
    if cfg.method == "lmed":
        r = x - local_linear_median(x, cfg.median_kernel // 2)
        return np.abs(r), robust_sigma(r)
    # hp: 2차 차분 d2[i] 는 x[i+1] 에 중심. 단일 스파이크 a 는 중심에서 -2a 로 나타난다.
    d2 = np.diff(x, 2)
    r2 = d2 - median_filter(d2, size=cfg.median_kernel, mode="nearest")
    absr = np.zeros_like(x)
    absr[1:-1] = np.abs(r2) / 2.0                  # 스파이크 진폭(code) 스케일
    sig = robust_sigma(r2) / 2.0                   # 같은 스케일의 잡음 σ
    return absr, sig


def detect_block(x: np.ndarray, cfg: GlitchConfig, code_min: int, code_max: int):
    """한 블록에 대한 (spike, sat, stuck, |residual|, sigma) 계산."""
    absr, rsig = spike_residual(x, cfg)
    sigma = noise_sigma(x)
    thr = max(cfg.spike_k * rsig, cfg.spike_min_abs)
    spike = absr > thr
    sat = _run_mask((x >= code_max) | (x <= code_min), cfg.sat_min_run)
    stuck = _stuck_mask(x, cfg.stuck_min_run) & ~sat
    return spike, sat, stuck, absr, sigma


def _merge(flag_idx: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """정렬된 플래그 인덱스를 gap 이내끼리 묶어 [start, end) 구간 목록으로."""
    if flag_idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(flag_idx) > gap)
    starts = np.concatenate(([flag_idx[0]], flag_idx[breaks + 1]))
    ends = np.concatenate((flag_idx[breaks], [flag_idx[-1]])) + 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def dominant_freq(x: np.ndarray, fs: float) -> float:
    """블록의 가장 큰 스펙트럼 성분 주파수(DC 제외)."""
    x = x - x.mean()
    X = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    X[:4] = 0
    return float(np.argmax(X) * fs / x.size)


def choose_method(dump: AdcDump, cfg: GlitchConfig) -> tuple[str, float | None]:
    """auto 모드: 앞부분 64k 샘플로 주 신호 주파수를 보고 잔차 방식을 고른다.

    v3(lmed)는 곡률을 1차로만 보정하므로 주기당 샘플 수가 적은(빠른) 신호에서
    잔차 σ 가 커져 감도가 떨어진다 → 그 경우 곡률에 강한 v2(hp)를 쓴다.
    """
    if cfg.method != "auto":
        return cfg.method, None
    f = dominant_freq(dump.read(0, min(len(dump), 1 << 16)), dump.meta.fs)
    return ("hp" if f > dump.meta.fs * cfg.auto_hp_ratio else "lmed"), f


def detect(dump: AdcDump, cfg: GlitchConfig | None = None, progress=None) -> DetectionResult:
    cfg = cfg or GlitchConfig()
    meta = dump.meta
    n = len(dump)
    method, f_dom = choose_method(dump, cfg)
    run_cfg = replace(cfg, method=method)
    if method in ("hp", "median") and cfg.spike_k == GlitchConfig.spike_k:
        run_cfg = replace(run_cfg, spike_k=12.0)  # v1/v2 는 잔차 σ 스케일이 달라 k=12 가 적정

    env_bin = max(1, -(-n // cfg.envelope_bins))
    n_bins = -(-n // env_bin)
    env_min = np.full(n_bins, np.inf)
    env_max = np.full(n_bins, -np.inf)

    # 이벤트 경계는 청크를 넘어갈 수 있으므로, 플래그 인덱스와 종류별 플래그를
    # 모아 두었다가 마지막에 한꺼번에 병합한다. (플래그는 전체의 극히 일부)
    idx_parts, kind_parts, dev_parts = [], [], []
    sigmas = []
    noisy_chunks = 0
    s1 = s2 = 0.0
    cmin, cmax = np.inf, -np.inf

    for core_start, core_end, ext_start, block in dump.iter_chunks(cfg.chunk, cfg.pad):
        spike, sat, stuck, absr, sigma = detect_block(block, run_cfg, meta.code_min, meta.code_max)
        a, b = core_start - ext_start, core_end - ext_start
        core = block[a:b]
        sigmas.append(sigma)
        s1 += float(core.sum())
        s2 += float(np.dot(core, core))
        cmin = min(cmin, float(core.min()))
        cmax = max(cmax, float(core.max()))

        # 포락선(min/max) : 구간 경계에서 reduceat 으로 한 번에 계산
        b0 = core_start // env_bin
        edges = np.arange((b0 + 1) * env_bin, core_end, env_bin) - core_start
        starts = np.concatenate(([0], edges)).astype(np.intp)
        mins = np.minimum.reduceat(core, starts)
        maxs = np.maximum.reduceat(core, starts)
        bins = b0 + np.arange(starts.size)
        env_min[bins] = np.minimum(env_min[bins], mins)
        env_max[bins] = np.maximum(env_max[bins], maxs)

        if spike[a:b].mean() > cfg.max_flag_ratio:
            noisy_chunks += 1
        kind = np.zeros(b - a, dtype=np.int8)  # 0 없음, 1 SAT, 2 STUCK, 3 SPIKE
        kind[spike[a:b]] = 3
        kind[stuck[a:b]] = 2
        kind[sat[a:b]] = 1
        local = np.flatnonzero(kind)
        if local.size:
            idx_parts.append(local + core_start)
            kind_parts.append(kind[local])
            dev_parts.append(absr[a:b][local])
        if progress:
            progress(core_end, n)

    events: list[GlitchEvent] = []
    flagged = 0
    if idx_parts:
        idx = np.concatenate(idx_parts)
        kinds = np.concatenate(kind_parts)
        devs = np.concatenate(dev_parts)
        flagged = int(idx.size)
        for s, e in _merge(idx, cfg.merge_gap):
            lo, hi = np.searchsorted(idx, [s, e])
            k = int(kinds[lo:hi].min())  # 숫자가 작을수록 우선순위 높음
            events.append(GlitchEvent(s, e, KINDS[k - 1], float(devs[lo:hi].max())))

    warnings = []
    if noisy_chunks:
        warnings.append(
            f"{noisy_chunks}개 청크에서 SPIKE 플래그 비율이 {cfg.max_flag_ratio*100:.1f}% 를 넘었습니다. "
            "신호 주파수가 높아(대략 fs/50 이상) 잔차 기준선이 신호를 따라가지 못했을 수 있습니다. "
            "결과 이벤트가 과도하게 병합됐을 수 있으니 spike_k 를 높이거나 결과를 직접 확인하세요.")
    mean = s1 / n
    return DetectionResult(
        events=events,
        n_samples=n,
        sigma_est=float(np.median(sigmas)),
        dc_mean=mean,
        rms=float(np.sqrt(max(s2 / n - mean * mean, 0.0))),
        code_min_seen=int(cmin),
        code_max_seen=int(cmax),
        env_min=env_min,
        env_max=env_max,
        env_bin=env_bin,
        flagged_samples=flagged,
        warnings=warnings,
        method=method,
        spike_k=run_cfg.spike_k,
        dominant_hz=f_dom,
    )
