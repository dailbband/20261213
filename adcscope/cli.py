"""명령줄 인터페이스.

    python -m adcscope generate  --out samples/ --seconds 2
    python -m adcscope analyze   samples/adc_dump.bin --log samples/comm_error.log --out out/
    python -m adcscope logs      samples/comm_error.log

종료 코드: 0 정상, 1 입력 오류, 3 --fail-on-glitch 지정 시 글리치 검출(CI 게이트용)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .glitch import GlitchConfig
from .io import DumpMeta, load_meta, sidecar_path


def _progress(done: int, total: int) -> None:
    pct = done / total * 100
    bar = "#" * int(pct / 4)
    print(f"\r  탐지 진행 [{bar:<25}] {pct:5.1f}%", end="", file=sys.stderr, flush=True)
    if done >= total:
        print(file=sys.stderr)


def cmd_generate(a) -> int:
    from .synth import generate

    rates = None
    if a.glitch_rate is not None:
        r = a.glitch_rate
        rates = {"SPIKE": r * 0.7, "SATURATION": r * 0.12, "STUCK": r * 0.18}
    truth = generate(a.out, seconds=a.seconds, fs=a.fs, bits=a.bits, f0=a.f0, seed=a.seed,
                     glitch_rates=rates)
    size = Path(a.out, "adc_dump.bin").stat().st_size
    print(f"생성 완료: {a.out}/adc_dump.bin ({size / 1e6:.1f} MB, {truth['n_samples']:,} samples)")
    print(f"           {a.out}/comm_error.log ({truth['log']['lines']:,} lines)")
    print(f"           주입한 글리치 {len(truth['events'])}건 → {a.out}/ground_truth.json")
    return 0


def _resolve_meta(a) -> DumpMeta:
    meta_path = Path(a.meta) if a.meta else sidecar_path(a.dump)
    if meta_path.exists():
        meta = load_meta(meta_path)
    elif a.fs:
        meta = DumpMeta(fs=a.fs)
    else:
        raise FileNotFoundError(f"메타데이터 {meta_path} 가 없습니다. --meta 또는 --fs 를 지정하세요.")
    # 명령줄 값이 있으면 사이드카보다 우선
    for k in ("fs", "bits", "dtype", "start_time"):
        v = getattr(a, k, None)
        if v is not None:
            setattr(meta, k, v)
    return meta


def cmd_analyze(a) -> int:
    from .pipeline import analyze

    meta = _resolve_meta(a)
    cfg = GlitchConfig(method=a.method, spike_k=a.spike_k, stuck_min_run=a.stuck_min_run,
                       merge_gap=a.merge_gap, chunk=a.chunk)
    print(f"분석 시작: {a.dump} ({meta.fs/1e6:g} MS/s, {meta.bits}-bit, {meta.dtype})", file=sys.stderr)
    s = analyze(a.dump, meta, a.out, log_path=a.log, truth_path=a.truth, cfg=cfg, nfft=a.nfft,
                max_segments=a.max_segments, log_window_ms=(a.before_ms, a.after_ms),
                progress=None if a.quiet else _progress)
    g, raw, clean = s["glitches"], s["spectrum"]["raw"], s["spectrum"]["clean"]
    print()
    print(f"  샘플        {s['input']['samples']:,}  ({s['input']['duration_s']} s)")
    gc = s["glitch_config"]
    print(f"  잡음 σ      {s['signal']['noise_sigma_code']} code")
    print(f"  탐지 방식    {gc['method_used']} (k={gc['spike_k_used']}"
          + (f", 주 신호 {gc['auto_dominant_hz']:.0f} Hz 기준 자동 선택)" if gc["auto_dominant_hz"] else ")"))
    print(f"  글리치      {g['total']}건  " + "  ".join(f"{k}={v}" for k, v in g["by_kind"].items()))
    line = f"  ENOB        원본 {raw['enob_bits']:.2f} bit"
    if clean:
        line += f"  →  글리치 제외 {clean['enob_bits']:.2f} bit  (SFDR {clean['sfdr_dbc']:.1f} dBc)"
    print(line)
    if "correlation" in s:
        c = s["correlation"]
        print(f"  로그 상관    글리치의 {c['event_match_rate']*100:.0f}%가 에러 직후 발생 "
              f"(중앙 지연 {c['median_lag_ms']} ms)")
        top = ", ".join(f"{k} {v}" for k, v in list(c["matched_by_log_type"].items())[:3])
        print(f"               연결된 로그: {top}")
    if "evaluation" in s:
        e = s["evaluation"]
        print(f"  정답 비교    precision {e['precision']}  recall {e['recall']}  F1 {e['f1']}")
    print(f"  처리 시간    {s['performance']['total_s']} s  (분석 처리량 {s['performance']['throughput_msps']} MS/s, 그래프 제외)")
    for w in s.get("warnings", []):
        print(f"  [경고] {w}")
    print(f"\n결과: {a.out}/report.html  (요약 summary.json, 이벤트 events.csv)")
    if a.fail_on_glitch and g["total"] > 0:
        return 3
    return 0


def cmd_logs(a) -> int:
    from .logparse import find_bursts, parse_log

    lg = parse_log(a.log)
    _, _, bursts = find_bursts(lg.err_times, lg.first_ts or 0, lg.last_ts or 0, bin_s=a.bin_ms / 1e3)
    out = {
        "lines": lg.total_lines, "parsed": lg.parsed, "malformed": lg.malformed,
        "malformed_examples": lg.malformed_examples, "by_level": dict(lg.by_level),
        "errors_by_source_type": dict(lg.by_source_type.most_common()), "bursts": bursts,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adcscope", description="대용량 ADC 덤프·통신 에러 로그 글리치 분석기")
    p.add_argument("--version", action="version", version=f"adcscope {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="합성 샘플 데이터(덤프+로그+정답) 생성")
    g.add_argument("--out", default="samples")
    g.add_argument("--seconds", type=float, default=2.0, help="캡처 길이 [s] (600 이면 약 1.2 GB)")
    g.add_argument("--fs", type=float, default=1e6)
    g.add_argument("--bits", type=int, default=12)
    g.add_argument("--f0", type=float, default=1000.0, help="테스트 톤 주파수 [Hz]")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--glitch-rate", type=float, default=None, help="초당 글리치 수(기본 18.5)")
    g.set_defaults(func=cmd_generate)

    an = sub.add_parser("analyze", help="덤프 분석 및 리포트 생성")
    an.add_argument("dump", help="원시 ADC 덤프(.bin)")
    an.add_argument("--meta", help="메타데이터 JSON (기본: 덤프와 같은 이름의 .json)")
    an.add_argument("--log", help="통신 에러 로그 (상관 분석)")
    an.add_argument("--truth", help="ground_truth.json (탐지 성능 평가)")
    an.add_argument("--out", default="out")
    an.add_argument("--fs", type=float, help="샘플링 주파수 [Hz] (메타데이터 덮어쓰기)")
    an.add_argument("--bits", type=int)
    an.add_argument("--dtype", choices=["int16", "uint16", "int32", "float32"])
    an.add_argument("--start-time", dest="start_time", help="첫 샘플 시각 ISO8601")
    an.add_argument("--spike-k", type=float, default=8.0,
                    help="스파이크 임계값 배수(× 잔차 σ). hp/median 은 미지정 시 12")
    an.add_argument("--method", choices=["auto", "lmed", "hp", "median"], default="auto",
                    help="스파이크 잔차 방식 (auto: 신호 주파수로 lmed/hp 자동 선택)")
    an.add_argument("--stuck-min-run", type=int, default=32)
    an.add_argument("--merge-gap", type=int, default=64)
    an.add_argument("--chunk", type=int, default=1 << 20, help="청크 크기 [samples]")
    an.add_argument("--nfft", type=int, default=1 << 15)
    an.add_argument("--max-segments", type=int, default=512, help="스펙트럼 평균 세그먼트 상한(0=전체)")
    an.add_argument("--before-ms", type=float, default=5.0, help="상관 창: 글리치 이전 [ms]")
    an.add_argument("--after-ms", type=float, default=1.0, help="상관 창: 글리치 이후 [ms]")
    an.add_argument("--fail-on-glitch", action="store_true", help="글리치가 있으면 종료코드 3")
    an.add_argument("-q", "--quiet", action="store_true")
    an.set_defaults(func=cmd_analyze)

    lg = sub.add_parser("logs", help="로그만 빠르게 요약(JSON)")
    lg.add_argument("log")
    lg.add_argument("--bin-ms", type=float, default=50.0)
    lg.set_defaults(func=cmd_logs)
    return p


def _utf8_console() -> None:
    """Windows 에서 출력이 파이프/파일로 갈 때 cp949·cp1252 로 한글이 깨지거나
    UnicodeEncodeError 가 나는 것을 막는다."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    args = build_parser().parse_args(argv)
    if getattr(args, "max_segments", None) == 0:
        args.max_segments = None
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
