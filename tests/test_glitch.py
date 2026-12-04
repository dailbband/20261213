import numpy as np
import pytest

from adcscope.evaluate import evaluate
from adcscope.glitch import GlitchConfig, detect, local_linear_median, noise_sigma
from adcscope.io import AdcDump, load_meta


def _open(d):
    return AdcDump(d / "adc_dump.bin", load_meta(d / "adc_dump.json"))


def test_detects_injected_glitches(sample):
    d, truth = sample
    with _open(d) as dump:
        res = detect(dump)
    ev = evaluate(res.events, truth["events"])
    assert ev["recall"] >= 0.95
    assert ev["precision"] >= 0.95
    assert res.method == "lmed"  # 1 kHz 톤 → 자동으로 v3


def test_result_independent_of_chunk_size(sample):
    """청크 경계에서 이벤트가 쪼개지거나 사라지면 안 된다."""
    d, _ = sample
    with _open(d) as dump:
        big = detect(dump, GlitchConfig(chunk=1 << 20))
        small = detect(dump, GlitchConfig(chunk=10_007))  # 일부러 소수 크기
    assert [(e.start, e.end, e.kind) for e in big.events] == \
           [(e.start, e.end, e.kind) for e in small.events]


def test_stuck_run_across_chunk_boundary(write_dump):
    rng = np.random.default_rng(0)
    x = 500 * np.sin(2 * np.pi * 1000 * np.arange(200_000) / 1e6) + rng.normal(0, 1.5, 200_000)
    x[99_950:100_150] = x[99_949]  # 청크 경계(100_000)를 가로지르는 200 샘플 정지
    p, meta = write_dump(x)
    with AdcDump(p, meta) as dump:
        res = detect(dump, GlitchConfig(chunk=100_000))
    stuck = [e for e in res.events if e.kind == "STUCK"]
    assert len(stuck) == 1
    assert abs(stuck[0].start - 99_950) <= 2 and abs(stuck[0].end - 100_150) <= 2


def test_saturation_classified(write_dump):
    x = np.random.default_rng(1).normal(0, 2, 50_000)
    x[20_000:20_050] = 2047
    p, meta = write_dump(x)
    with AdcDump(p, meta) as dump:
        res = detect(dump)
    assert [e.kind for e in res.events] == ["SATURATION"]


def test_clean_signal_has_no_events(write_dump):
    t = np.arange(300_000) / 1e6
    x = 1800 * np.sin(2 * np.pi * 1000 * t) + np.random.default_rng(2).normal(0, 1.1, t.size)
    p, meta = write_dump(x)
    with AdcDump(p, meta) as dump:
        res = detect(dump)
    assert res.events == []
    assert res.warnings == []


def test_noise_sigma_independent_of_slope():
    """v1 버그 회귀 테스트: 기울기가 큰 사인에서도 σ 가 0 으로 나오면 안 된다."""
    rng = np.random.default_rng(3)
    t = np.arange(200_000) / 1e6
    x = np.round(1825 * np.sin(2 * np.pi * 1000 * t) + rng.normal(0, 1.1, t.size))
    assert noise_sigma(x) == pytest.approx(np.sqrt(1.1**2 + 1 / 12), rel=0.15)


def test_local_linear_median_matches_numpy_median():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 5, 5000).cumsum()
    xp = np.pad(x, 4, mode="edge")
    s = np.diff(x)
    from scipy.ndimage import median_filter
    s = median_filter(s, 9, mode="nearest")
    s = np.concatenate((s[:1], 0.5 * (s[:-1] + s[1:]), s[-1:]))
    preds = np.stack([xp[4 + o:4 + o + x.size] - o * s for o in [-4, -3, -2, -1, 1, 2, 3, 4]])
    np.testing.assert_allclose(local_linear_median(x), np.median(preds, axis=0))


def test_auto_switches_to_hp_for_fast_signal(write_dump):
    t = np.arange(200_000) / 1e6
    x = 1500 * np.sin(2 * np.pi * 20_000 * t) + np.random.default_rng(5).normal(0, 1.1, t.size)
    x[50_000] += 400
    p, meta = write_dump(x)
    with AdcDump(p, meta) as dump:
        res = detect(dump)
    assert res.method == "hp"
    assert len(res.events) == 1 and abs(res.events[0].start - 50_000) <= 2


def test_trailing_partial_sample_is_ignored(tmp_path):
    from adcscope.io import DumpMeta
    p = tmp_path / "odd.bin"
    p.write_bytes(np.arange(1000, dtype="<i2").tobytes() + b"\x01")  # 1 바이트 남음
    dump = AdcDump(p, DumpMeta(fs=1e6))
    assert len(dump) == 1000 and dump.trailing_bytes == 1
    dump.close()
