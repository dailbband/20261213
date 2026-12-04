import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adcscope.io import DumpMeta, save_meta  # noqa: E402
from adcscope.synth import generate  # noqa: E402


@pytest.fixture(scope="session")
def sample(tmp_path_factory):
    """1초 길이 합성 샘플(덤프+로그+정답). 세션 동안 한 번만 만든다."""
    d = tmp_path_factory.mktemp("sample")
    truth = generate(d, seconds=1.0, seed=21)
    return d, truth


@pytest.fixture
def write_dump(tmp_path):
    """numpy 배열을 int16 덤프 + 사이드카 메타로 저장하는 헬퍼."""

    def _write(x, fs=1e6, bits=12, name="d.bin", start_time="2026-01-01T00:00:00"):
        p = tmp_path / name
        np.asarray(np.round(x), dtype="<i2").tofile(p)
        meta = DumpMeta(fs=fs, bits=bits, start_time=start_time)
        save_meta(meta, p.with_suffix(".json"))
        return p, meta

    return _write


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))
