"""테스트용 합성 데이터 생성기.

실장비 없이도 누구나 바로 돌려볼 수 있도록, 다음을 만든다.

* adc_dump.bin / adc_dump.json : 12-bit ADC 원시 덤프 + 메타데이터
  - 1 kHz 테스트 톤(-1 dBFS) + 2·3차 고조파 + 50 kHz 간섭 스퍼 + 백색 잡음
  - 위치를 알고 있는 글리치(SPIKE / SATURATION / STUCK) 주입
* comm_error.log : 같은 시계로 찍힌 장비 통신 로그
  - 글리치 대부분의 직전에 SPI CRC / DMA overrun 에러를 남김(인과 관계 모사)
  - 글리치와 무관한 배경 에러, 짧은 에러 버스트, 형식이 깨진 줄 포함
* ground_truth.json : 주입한 글리치 위치(탐지 성능 평가용)

청크 단위로 파일에 쓰므로 --seconds 를 크게 주면 GB 단위 덤프도 만들 수 있다.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .io import DumpMeta, save_meta


def _plan_glitches(rng, n: int, fs: float, seconds: float, rates: dict,
                   spike_amp: tuple[int, int] = (150, 1500)) -> list[dict]:
    """서로 겹치지 않는 글리치 위치·종류·모양을 미리 정한다."""
    spec = {
        "SPIKE": lambda: int(rng.integers(1, 4)),
        "SATURATION": lambda: int(rng.integers(20, 200)),
        "STUCK": lambda: int(rng.integers(64, 600)),
    }
    plan = []
    for kind, per_s in rates.items():
        cnt = rng.poisson(per_s * seconds)
        for _ in range(cnt):
            plan.append({"kind": kind, "len": spec[kind]()})
    rng.shuffle(plan)
    min_gap = int(0.002 * fs)  # 글리치끼리 최소 2 ms 간격
    margin = int(0.005 * fs)
    grid = np.sort(rng.choice(np.arange(margin, n - margin, min_gap), size=len(plan), replace=False))
    # 격자(2 ms = 1 kHz 톤의 정수 주기)에만 놓으면 모든 글리치가 같은 위상에서 시작하므로
    # 격자 간격의 절반 안에서 무작위로 흔든다. (최대 글리치 600 + 지터 1000 < 간격 2000)
    starts = grid + rng.integers(0, min_gap // 2, size=grid.size)
    out = []
    for p, s in zip(plan, starts, strict=True):
        g = {"kind": p["kind"], "start": int(s), "end": int(s + p["len"])}
        if p["kind"] == "SPIKE":
            g["amp"] = int(rng.choice([-1, 1]) * rng.integers(spike_amp[0], spike_amp[1] + 1))
        elif p["kind"] == "SATURATION":
            g["rail"] = int(rng.choice([-1, 1]))
        out.append(g)
    return out


def generate(out_dir: str | Path, seconds: float = 2.0, fs: float = 1_000_000.0,
             bits: int = 12, f0: float = 1000.0, seed: int = 7,
             start_time: str = "2026-11-28T14:00:00.250000",
             glitch_rates: dict | None = None, spike_amp: tuple[int, int] = (150, 1500),
             chunk: int = 1 << 20) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    meta = DumpMeta(fs=fs, bits=bits, dtype="int16", signed=True, vref=1.0,
                    start_time=start_time, channel="CH0")
    fsa = meta.full_scale_amp
    amp = fsa * 10 ** (-1 / 20)                 # -1 dBFS
    h2, h3 = amp * 10 ** (-72 / 20), amp * 10 ** (-78 / 20)
    spur = fsa * 10 ** (-88 / 20)              # 50 kHz 간섭
    noise_sigma = 1.1                           # [code]
    rates = glitch_rates or {"SPIKE": 14.0, "SATURATION": 2.0, "STUCK": 2.5}
    plan = _plan_glitches(rng, n, fs, seconds, rates, spike_amp)
    gs = np.array([g["start"] for g in plan])
    ge = np.array([g["end"] for g in plan])

    bin_path = out / "adc_dump.bin"
    with open(bin_path, "wb") as f:
        for c0 in range(0, n, chunk):
            c1 = min(n, c0 + chunk)
            t = np.arange(c0, c1) / fs
            ph = 2 * np.pi * f0 * t
            x = (amp * np.sin(ph) + h2 * np.sin(2 * ph + 0.3) + h3 * np.sin(3 * ph + 1.1)
                 + spur * np.sin(2 * np.pi * 50_000 * t)
                 + np.random.default_rng(seed + 1 + c0 // chunk).normal(0, noise_sigma, c1 - c0))
            x = np.round(x)
            # 이 청크와 겹치는 글리치 주입 (청크 경계를 넘는 글리치도 처리)
            lo = np.searchsorted(ge, c0, side="right")
            hi = np.searchsorted(gs, c1, side="left")
            for g in plan[lo:hi]:
                s, e = max(g["start"], c0), min(g["end"], c1)
                if s >= e:
                    continue
                sl = slice(s - c0, e - c0)
                if g["kind"] == "SPIKE":
                    x[sl] += g["amp"]
                elif g["kind"] == "SATURATION":
                    x[sl] = meta.code_max if g["rail"] > 0 else meta.code_min
                else:  # STUCK: 직전 값을 붙잡고 있음
                    hold = x[sl.start - 1] if sl.start > 0 else x[sl.start]
                    if g["start"] < c0:
                        hold = g.get("_hold", hold)
                    g.setdefault("_hold", hold)
                    x[sl] = g["_hold"]
            np.clip(x, meta.code_min, meta.code_max, out=x)
            x.astype("<i2").tofile(f)
    save_meta(meta, out / "adc_dump.json")

    log_info = _write_log(out / "comm_error.log", rng, meta, n, plan, seconds)
    truth = {
        "fs": fs, "n_samples": n, "seed": seed,
        "signal": {"f0_hz": f0, "level_dbfs": -1.0, "noise_sigma_code": noise_sigma,
                   "h2_dbc": -72, "h3_dbc": -78, "spur_hz": 50_000, "spur_dbfs": -88},
        "events": [{k: v for k, v in g.items() if not k.startswith("_")} for g in plan],
        "log": log_info,
    }
    with open(out / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    return truth


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")


def _write_log(path: Path, rng, meta: DumpMeta, n: int, plan: list[dict], seconds: float) -> dict:
    t0 = meta.start_dt
    log_start = t0 - timedelta(seconds=0.25)
    log_end = t0 + timedelta(seconds=seconds + 0.25)
    span = (log_end - log_start).total_seconds()
    recs: list[tuple[datetime, str]] = []

    # 1) 주기적 정상 로그 (50 ms 마다 ADC 버퍼 플러시)
    seq = 0
    for k in range(int(span / 0.05)):
        ts = log_start + timedelta(seconds=k * 0.05)
        recs.append((ts, f"[INFO] ADC: buffer flush seq={seq} level=ok"))
        seq += 1

    # 2) 글리치 직전 원인 에러 (일부는 일부러 누락 → 로그로 설명 안 되는 글리치)
    caused = 0
    for g in plan:
        tg = t0 + timedelta(seconds=g["start"] / meta.fs)
        if g["kind"] in ("SPIKE", "SATURATION") and rng.random() < 0.8:
            lag = rng.uniform(0.2e-3, 1.5e-3)
            got = rng.integers(0, 0xFFFF)
            recs.append((tg - timedelta(seconds=lag),
                         f"[ERR ] SPI0: CRC mismatch (exp=0x{(got ^ 0x0400):04X} got=0x{got:04X}) "
                         f"frame={g['start'] // 256}"))
            caused += 1
        elif g["kind"] == "STUCK" and rng.random() < 0.85:
            lag = rng.uniform(0.05e-3, 0.8e-3)
            recs.append((tg - timedelta(seconds=lag),
                         f"[ERR ] DMA1: rx buffer overrun (dropped={int(rng.integers(64, 600))} words)"))
            caused += 1

    # 3) 글리치와 무관한 배경 에러 / 경고
    bg_msgs = [
        "[ERR ] UART1: framing error at byte {b}",
        "[ERR ] I2C2: NACK from addr 0x4{a}",
        "[WARN] UART1: rx timeout after 10 ms",
        "[ERR ] SPI0: transfer timeout (cs=1)",
        "[WARN] PMIC: VDD_ADC droop 3.21 V",
    ]
    bg = rng.poisson(4.0 * span)
    for _ in range(bg):
        ts = log_start + timedelta(seconds=float(rng.uniform(0, span)))
        m = bg_msgs[int(rng.integers(0, len(bg_msgs)))]
        recs.append((ts, m.format(b=int(rng.integers(0, 4096)), a=int(rng.integers(0, 9)))))

    # 4) 짧은 UART 에러 버스트(케이블 접촉 불량 모사)
    burst_t = log_start + timedelta(seconds=span * 0.62)
    for _ in range(40):
        ts = burst_t + timedelta(seconds=float(rng.uniform(0, 0.03)))
        recs.append((ts, "[ERR ] UART1: parity error"))

    recs.sort(key=lambda r: r[0])
    lines = [f"{_fmt(ts)} {msg}" for ts, msg in recs]
    # 5) 형식이 깨진 줄 (기록 중 전원 断 등)
    for pos, bad in [(len(lines) // 5, "2026-11-28 14:00:0"),
                     (len(lines) // 2, "\x00\x00\x00 garbage <<partial write>>"),
                     (len(lines) * 4 // 5, "[ERR ] SPI0 CRC mismatch (no timestamp)")]:
        lines.insert(pos, bad)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return {"lines": len(lines), "causal_errors": caused, "background": int(bg),
            "burst_at": _fmt(burst_t), "malformed": 3}
