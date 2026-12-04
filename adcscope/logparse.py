"""장비 통신 에러 로그 파서.

지원 형식(한 줄에 한 레코드):

    2026-11-28 14:00:01.234567 [ERR ] SPI0: CRC mismatch (exp=0x3A1F got=0x3A0F) frame=1203

파일을 한 줄씩 스트리밍으로 읽으므로 GB 단위 로그도 메모리 걱정 없이 처리한다.
형식이 깨진 줄은 버리지 않고 개수와 예시(줄 번호)를 남긴다.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?)\s+"
    r"\[(?P<level>[A-Z]+)\s*\]\s+"
    r"(?P<src>[A-Za-z0-9_]+):\s+(?P<msg>.*)$"
)

# 메시지 → 에러 유형. 위에서부터 먼저 걸리는 것을 쓴다.
ERROR_TYPES = [
    ("CRC", re.compile(r"\bcrc\b", re.I)),
    ("FRAMING", re.compile(r"framing", re.I)),
    ("PARITY", re.compile(r"parity", re.I)),
    ("OVERRUN", re.compile(r"overrun|overflow", re.I)),
    ("TIMEOUT", re.compile(r"time ?out", re.I)),
    ("NACK", re.compile(r"\bnack\b|not acknowledged", re.I)),
    ("SYNC_LOST", re.compile(r"sync (lost|loss)|lost sync", re.I)),
]
ERROR_LEVELS = {"ERR", "ERROR", "FATAL", "CRIT"}
LEVEL_ALIASES = {"ERROR": "ERR", "WARNING": "WARN", "CRIT": "FATAL"}


def classify(msg: str) -> str:
    for name, rx in ERROR_TYPES:
        if rx.search(msg):
            return name
    return "OTHER"


def parse_ts(s: str) -> float:
    """'YYYY-MM-DD HH:MM:SS.ffffff' → epoch 초(로컬 naive 기준)."""
    return datetime.fromisoformat(s.replace(" ", "T")).timestamp()


@dataclass
class LogSummary:
    path: str
    total_lines: int = 0
    parsed: int = 0
    malformed: int = 0
    malformed_examples: list[tuple[int, str]] = field(default_factory=list)
    by_level: Counter = field(default_factory=Counter)
    by_source: Counter = field(default_factory=Counter)      # ERR 레벨만
    by_type: Counter = field(default_factory=Counter)        # ERR 레벨만
    by_source_type: Counter = field(default_factory=Counter)
    err_times: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    err_types: list[str] = field(default_factory=list, repr=False)
    err_sources: list[str] = field(default_factory=list, repr=False)
    first_ts: float | None = None
    last_ts: float | None = None
    out_of_order: int = 0

    @property
    def n_errors(self) -> int:
        return int(self.err_times.size)


def parse_log(path: str | Path, max_examples: int = 5) -> LogSummary:
    summ = LogSummary(path=str(path))
    times: list[float] = []
    prev_ts = None
    # errors="replace": 장비 로그에 섞인 깨진 바이트 때문에 전체가 죽지 않도록
    with open(path, encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            summ.total_lines += 1
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            m = LINE_RE.match(line)
            if not m:
                summ.malformed += 1
                if len(summ.malformed_examples) < max_examples:
                    summ.malformed_examples.append((lineno, line[:120]))
                continue
            try:
                ts = parse_ts(m["ts"])
            except ValueError:
                summ.malformed += 1
                if len(summ.malformed_examples) < max_examples:
                    summ.malformed_examples.append((lineno, line[:120]))
                continue
            summ.parsed += 1
            level = LEVEL_ALIASES.get(m["level"], m["level"])
            summ.by_level[level] += 1
            if prev_ts is not None and ts < prev_ts:
                summ.out_of_order += 1
            prev_ts = ts
            summ.first_ts = ts if summ.first_ts is None else min(summ.first_ts, ts)
            summ.last_ts = ts if summ.last_ts is None else max(summ.last_ts, ts)
            if level in ERROR_LEVELS or level == "FATAL":
                etype = classify(m["msg"])
                src = m["src"]
                times.append(ts)
                summ.err_types.append(etype)
                summ.err_sources.append(src)
                summ.by_type[etype] += 1
                summ.by_source[src] += 1
                summ.by_source_type[f"{src}:{etype}"] += 1

    t = np.asarray(times)
    if summ.out_of_order:
        order = np.argsort(t, kind="stable")
        t = t[order]
        summ.err_types = [summ.err_types[i] for i in order]
        summ.err_sources = [summ.err_sources[i] for i in order]
    summ.err_times = t
    return summ


def find_bursts(err_times: np.ndarray, t0: float, t1: float, bin_s: float = 0.05,
                min_count: int = 5, k: float = 4.0, k_lo: float = 1.5) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """에러율이 평소보다 높은 구간(버스트)을 히스테리시스로 찾는다.

    시작 조건은 count ≥ max(min_count, μ + k·σ)(높은 임계값)이고, 일단 시작된 버스트는
    이웃 구간이 count ≥ max(2, μ + k_lo·σ)(낮은 임계값)인 동안 양쪽으로 넓힌다.
    한 임계값만 쓰면 버스트가 구간 경계에 걸쳤을 때 뒤쪽 절반이 잘려 나갔다(28+12건 →
    28건만 보고). 슈미트 트리거와 같은 원리.

    반환: (bin_edges, counts, bursts)
    """
    if t1 <= t0:
        t1 = t0 + bin_s
    edges = np.arange(t0, t1 + bin_s, bin_s)
    counts, _ = np.histogram(err_times, bins=edges)
    if counts.size == 0:
        return edges, counts, []
    mu, sd = counts.mean(), counts.std()
    hi = max(min_count, mu + k * sd)
    lo = max(2.0, mu + k_lo * sd)
    seeds = np.flatnonzero(counts >= hi)
    bursts = []
    used = np.zeros(counts.size, dtype=bool)
    for i in seeds:
        if used[i]:
            continue
        a = b = i
        while a - 1 >= 0 and counts[a - 1] >= lo:
            a -= 1
        while b + 1 < counts.size and counts[b + 1] >= lo:
            b += 1
        used[a:b + 1] = True
        bursts.append({"start": float(edges[a]), "end": float(edges[b + 1]),
                       "count": int(counts[a:b + 1].sum())})
    return edges, counts, bursts
