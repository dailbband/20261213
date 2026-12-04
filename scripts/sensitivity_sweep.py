"""스파이크 진폭별 검출률 실험: v1(메디안) vs v2(2차 차분) vs v3(국소 선형 메디안)
→ docs/images/sensitivity.png

    python scripts/sensitivity_sweep.py

잡음 σ ≈ 1.2 code, 1 kHz -1 dBFS 톤(최대 기울기 ≈ 11.5 code/sample) 위에
진폭이 정해진 스파이크만 1초에 200개 주입하고, 방식·임계값 배수별 재현율과
오탐 수를 측정한다.
"""
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adcscope.evaluate import evaluate  # noqa: E402
from adcscope.glitch import GlitchConfig, detect  # noqa: E402
from adcscope.io import AdcDump, load_meta  # noqa: E402
from adcscope.synth import generate  # noqa: E402

AMPS = [4, 6, 8, 10, 12, 16, 20, 30, 50, 100]
CASES = [("median", 12.0, "v1 median residual (k=12)"),
         ("hp", 12.0, "v2 2nd-diff residual (k=12)"),
         ("lmed", 8.0, "v3 local-linear median (k=8, default)")]


def main(out_png: str = "docs/images/sensitivity.png") -> None:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for a in AMPS:
            d = Path(tmp) / f"a{a}"
            truth = generate(d, seconds=1.0, seed=100 + a, spike_amp=(a, a),
                             glitch_rates={"SPIKE": 200.0})
            with AdcDump(d / "adc_dump.bin", load_meta(d / "adc_dump.json")) as dump:
                for i, (m, k, _) in enumerate(CASES):
                    det = detect(dump, GlitchConfig(method=m, spike_k=k, spike_min_abs=0.0))
                    ev = evaluate(det.events, truth["events"])
                    rows.append((a, i, ev["recall"], ev["false_positive"]))
                    print(f"amp={a:4d}  {m:6s} k={k:4.0f}  recall={ev['recall']:.3f}  FP={ev['false_positive']}")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    styles = ["s--", "o-", "^-"]
    for i, (_, _, label) in enumerate(CASES):
        r = [x for x in rows if x[1] == i]
        ax.plot([x[0] for x in r], [x[2] * 100 for x in r], styles[i], label=label)
    total_fp = sum(x[3] for x in rows)
    ax.text(0.98, 0.06, f"false positives: {total_fp} in all {len(rows)} runs",
            transform=ax.transAxes, ha="right", fontsize=8.5, color="#444")
    ax.set_xscale("log")
    ax.set_xlabel("spike amplitude [code]  (noise sigma ~ 1.2 code, 1 kHz -1 dBFS tone)")
    ax.set_ylabel("recall [%]")
    ax.set_title("Spike detection rate vs amplitude")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    print("saved", out_png)


if __name__ == "__main__":
    main()
