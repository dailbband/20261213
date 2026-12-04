"""글리치 이벤트 ↔ 통신 에러 로그 시간 상관 분석.

글리치 시작 시각 직전 `before` 초 ~ 직후 `after` 초 안에 ERR 로그가 있으면
"원인 후보"로 연결한다. 반대로 각 에러 뒤에 글리치가 따라왔는지도 센다.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .glitch import GlitchEvent
from .io import DumpMeta
from .logparse import LogSummary


def event_times(events: list[GlitchEvent], meta: DumpMeta) -> np.ndarray:
    if meta.start_dt is None:
        raise ValueError("상관 분석에는 메타데이터의 start_time 이 필요합니다")
    t0 = meta.start_dt.timestamp()
    return np.array([t0 + e.start / meta.fs for e in events])


def correlate(events: list[GlitchEvent], meta: DumpMeta, log: LogSummary,
              n_samples: int, before: float = 0.005, after: float = 0.001) -> dict:
    tg = event_times(events, meta)
    te = log.err_times
    matches: list[dict | None] = []
    lags = []
    type_counter: Counter = Counter()
    kind_matched: Counter = Counter()
    kind_total: Counter = Counter(e.kind for e in events)

    for ev, t in zip(events, tg, strict=True):
        lo = np.searchsorted(te, t - before, side="left")
        hi = np.searchsorted(te, t + after, side="right")
        if hi > lo:
            # 글리치 시각에 가장 가까운(대개 직전) 에러를 대표로
            j = lo + int(np.argmin(np.abs(te[lo:hi] - t)))
            lag_ms = (t - te[j]) * 1e3
            lags.append(lag_ms)
            et = log.err_types[j]
            src = log.err_sources[j]
            type_counter[f"{src}:{et}"] += 1
            kind_matched[ev.kind] += 1
            matches.append({"log_type": et, "log_source": src, "lag_ms": round(lag_ms, 3)})
        else:
            matches.append(None)

    # 에러 → 글리치 방향: 녹화 구간 안의 에러만 대상
    t_start = meta.start_dt.timestamp()
    t_end = t_start + n_samples / meta.fs
    in_rec = (te >= t_start) & (te <= t_end)
    followed = 0
    if events and in_rec.any():
        tg_sorted = np.sort(tg)
        for t in te[in_rec]:
            k = np.searchsorted(tg_sorted, t - after, side="left")
            if k < tg_sorted.size and tg_sorted[k] <= t + before:
                followed += 1

    n = len(events)
    n_match = sum(m is not None for m in matches)
    return {
        "window_ms": {"before": before * 1e3, "after": after * 1e3},
        "events": n,
        "events_with_log_error": n_match,
        "event_match_rate": round(n_match / n, 4) if n else 0.0,
        "median_lag_ms": round(float(np.median(lags)), 3) if lags else None,
        "matched_by_log_type": dict(type_counter.most_common()),
        "match_rate_by_glitch_kind": {
            k: round(kind_matched[k] / kind_total[k], 4) for k in sorted(kind_total)
        },
        "log_errors_in_recording": int(in_rec.sum()),
        "log_errors_followed_by_glitch": followed,
        "per_event": matches,
    }
