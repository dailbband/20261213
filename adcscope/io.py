"""ADC 원시 덤프 입출력.

대용량(GB 단위) 파일을 RAM에 한 번에 올리지 않도록 청크 단위로 잘라 읽는다.
처음에는 numpy.memmap 을 썼지만, 순차 스캔이 끝나면 읽은 페이지가 모두 프로세스
RSS 로 잡혀 1.2 GB 파일에서 피크 메모리가 1.48 GB 까지 올랐다. 지금은 필요한
구간만 np.fromfile(offset=...) 으로 읽어 메모리 사용량이 청크 크기에 묶인다. 각 청크는 앞뒤로 `pad` 샘플의 여유 구간을 함께
돌려주어 필터·런(run) 검사에서 청크 경계 효과가 생기지 않게 한다.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DTYPES = {
    "int16": "<i2",
    "uint16": "<u2",
    "int32": "<i4",
    "float32": "<f4",
}


@dataclass
class DumpMeta:
    """덤프 파일 옆에 두는 사이드카(.json) 메타데이터."""

    fs: float                      # 샘플링 주파수 [Hz]
    bits: int = 12                 # ADC 분해능 [bit]
    dtype: str = "int16"           # 파일에 저장된 샘플 자료형
    signed: bool = True            # 부호 있는 코드(2의 보수)인지 여부
    vref: float = 1.0              # 풀스케일 피크 전압 [V]
    start_time: str | None = None  # 첫 샘플 시각 (ISO 8601)
    channel: str = "CH0"

    @property
    def code_min(self) -> int:
        return -(1 << (self.bits - 1)) if self.signed else 0

    @property
    def code_max(self) -> int:
        return (1 << (self.bits - 1)) - 1 if self.signed else (1 << self.bits) - 1

    @property
    def full_scale_amp(self) -> float:
        """풀스케일 사인파의 진폭 [code]."""
        return float(1 << (self.bits - 1))

    @property
    def start_dt(self) -> datetime | None:
        return datetime.fromisoformat(self.start_time) if self.start_time else None

    def index_to_time(self, idx: int) -> datetime | None:
        if self.start_dt is None:
            return None
        return self.start_dt + timedelta(seconds=idx / self.fs)


def load_meta(path: str | Path) -> DumpMeta:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    known = {k: raw[k] for k in DumpMeta.__dataclass_fields__ if k in raw}
    if "fs" not in known:
        raise ValueError(f"{path}: 메타데이터에 'fs'(샘플링 주파수)가 없습니다")
    return DumpMeta(**known)


def save_meta(meta: DumpMeta, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(meta), f, indent=2, ensure_ascii=False)


def sidecar_path(bin_path: str | Path) -> Path:
    return Path(bin_path).with_suffix(".json")


class AdcDump:
    """구간 단위로 읽는 ADC 덤프 리더(파일 전체를 메모리에 올리지 않음)."""

    def __init__(self, path: str | Path, meta: DumpMeta):
        self.path = Path(path)
        self.meta = meta
        if meta.dtype not in DTYPES:
            raise ValueError(f"지원하지 않는 dtype: {meta.dtype} (가능: {', '.join(DTYPES)})")
        self.dtype = np.dtype(DTYPES[meta.dtype])
        size = self.path.stat().st_size
        self.n = size // self.dtype.itemsize
        # 기록 중 끊긴 파일은 끝에 덜 쓰인 바이트가 남을 수 있다 → 무시하고 개수를 보고
        self.trailing_bytes = size - self.n * self.dtype.itemsize
        if self.n == 0:
            raise ValueError(f"{self.path}: 샘플이 하나도 없습니다 ({size} bytes)")
        self._fh = open(self.path, "rb")

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __len__(self) -> int:
        return int(self.n)

    @property
    def duration(self) -> float:
        return len(self) / self.meta.fs

    def read(self, start: int, stop: int) -> np.ndarray:
        start = max(0, start)
        stop = min(len(self), stop)
        if stop <= start:
            return np.empty(0)
        self._fh.seek(start * self.dtype.itemsize)
        x = np.fromfile(self._fh, dtype=self.dtype, count=stop - start)
        return x.astype(np.float64)

    def iter_chunks(self, chunk: int, pad: int) -> Iterator[tuple[int, int, int, np.ndarray]]:
        """(core_start, core_end, ext_start, block) 를 순서대로 돌려준다.

        block 은 [ext_start, core_end + pad) 구간의 float64 배열이며,
        core 구간은 block[core_start-ext_start : core_end-ext_start] 이다.
        """
        n = len(self)
        for core_start in range(0, n, chunk):
            core_end = min(n, core_start + chunk)
            ext_start = max(0, core_start - pad)
            ext_end = min(n, core_end + pad)
            yield core_start, core_end, ext_start, self.read(ext_start, ext_end)
