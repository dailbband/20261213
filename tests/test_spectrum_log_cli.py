import numpy as np
import pytest

from adcscope.cli import main
from adcscope.correlate import correlate
from adcscope.glitch import detect
from adcscope.io import AdcDump, load_meta
from adcscope.logparse import classify, find_bursts, parse_log
from adcscope.spectrum import tone_metrics, welch

from .conftest import load_json


def test_tone_metrics_on_clean_sine(write_dump):
    fs, n, sigma = 1e6, 1 << 20, 1.1
    t = np.arange(n) / fs
    a = 2048 * 10 ** (-1 / 20)
    x = a * np.sin(2 * np.pi * 1000 * t) + np.random.default_rng(0).normal(0, sigma, n)
    p, meta = write_dump(x)
    with AdcDump(p, meta) as dump:
        m = tone_metrics(welch(dump), fs, meta.full_scale_amp)
    assert m["fundamental_hz"] == pytest.approx(1000, abs=1)
    assert m["signal_dbfs"] == pytest.approx(-1, abs=0.1)
    # 이론 SNR = 20log10((a/√2) / √(σ²+1/12))
    snr_theory = 20 * np.log10((a / np.sqrt(2)) / np.sqrt(sigma**2 + 1 / 12))
    assert m["snr_db"] == pytest.approx(snr_theory, abs=0.7)


def test_glitch_free_spectrum_recovers_enob(sample):
    d, _ = sample
    with AdcDump(d / "adc_dump.bin", load_meta(d / "adc_dump.json")) as dump:
        res = detect(dump)
        raw = tone_metrics(welch(dump, nfft=1 << 14), dump.meta.fs, dump.meta.full_scale_amp)
        excl = [(e.start - 256, e.end + 256) for e in res.events]
        clean = tone_metrics(welch(dump, nfft=1 << 14, exclude=excl), dump.meta.fs,
                             dump.meta.full_scale_amp)
    assert clean["segments_used"] > 0
    assert clean["enob_bits"] > raw["enob_bits"] + 2


def test_log_parser_counts_and_malformed(sample):
    d, truth = sample
    lg = parse_log(d / "comm_error.log")
    assert lg.malformed == 3
    assert lg.parsed + lg.malformed == lg.total_lines
    assert lg.by_type["CRC"] > 0 and lg.by_type["PARITY"] >= 40
    assert np.all(np.diff(lg.err_times) >= 0)


@pytest.mark.parametrize("msg,etype", [
    ("CRC mismatch (exp=0x1 got=0x2)", "CRC"), ("rx buffer overrun", "OVERRUN"),
    ("framing error at byte 3", "FRAMING"), ("NACK from addr 0x40", "NACK"),
    ("transfer timeout (cs=1)", "TIMEOUT"), ("something odd", "OTHER"),
])
def test_classify(msg, etype):
    assert classify(msg) == etype


def test_burst_detection_finds_uart_burst(sample):
    d, _ = sample
    lg = parse_log(d / "comm_error.log")
    _, _, bursts = find_bursts(lg.err_times, lg.first_ts, lg.last_ts)
    assert len(bursts) >= 1 and max(b["count"] for b in bursts) >= 40


def test_correlation_links_glitches_to_spi_crc(sample):
    d, _ = sample
    with AdcDump(d / "adc_dump.bin", load_meta(d / "adc_dump.json")) as dump:
        res = detect(dump)
        c = correlate(res.events, dump.meta, parse_log(d / "comm_error.log"), len(dump))
    assert c["event_match_rate"] >= 0.5
    assert next(iter(c["matched_by_log_type"])) == "SPI0:CRC"
    assert 0 < c["median_lag_ms"] < 2


def test_cli_end_to_end(sample, tmp_path):
    d, _ = sample
    out = tmp_path / "out"
    rc = main(["analyze", str(d / "adc_dump.bin"), "--log", str(d / "comm_error.log"),
               "--truth", str(d / "ground_truth.json"), "--out", str(out), "-q"])
    assert rc == 0
    for f in ["report.html", "report.md", "summary.json", "events.csv",
              "figures/overview.png", "figures/spectrum.png", "figures/log_timeline.png"]:
        assert (out / f).exists(), f
    s = load_json(out / "summary.json")
    assert s["evaluation"]["f1"] >= 0.95
    assert s["glitches"]["total"] == len((out / "events.csv").read_text().splitlines()) - 1


def test_cli_fail_on_glitch_and_missing_file(sample, tmp_path):
    d, _ = sample
    rc = main(["analyze", str(d / "adc_dump.bin"), "--out", str(tmp_path / "o"), "-q",
               "--fail-on-glitch"])
    assert rc == 3
    assert main(["analyze", str(tmp_path / "nope.bin"), "--out", str(tmp_path / "o2"), "-q"]) == 1
