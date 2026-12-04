"""summary dict → Markdown / 단일 파일 HTML 리포트."""
from __future__ import annotations

import base64
import html
from pathlib import Path

KIND_KO = {"SPIKE": "스파이크", "SATURATION": "포화(레일 고착)", "STUCK": "코드 정지"}


def _findings(s: dict) -> list[str]:
    """숫자를 사람이 읽는 결론 문장으로 바꾼다."""
    out = [f"⚠ {w}" for w in s.get("warnings", [])]
    g = s["glitches"]
    if g["total"] == 0:
        out.append("글리치가 검출되지 않았습니다.")
    else:
        kinds = ", ".join(f"{KIND_KO[k]} {v}건" for k, v in g["by_kind"].items() if v)
        out.append(f"글리치 {g['total']}건 검출({kinds}), 초당 {g['rate_per_s']}건.")
    raw, clean = s["spectrum"]["raw"], s["spectrum"]["clean"]
    if clean:
        d = clean["enob_bits"] - raw["enob_bits"]
        out.append(f"글리치 구간을 제외하면 ENOB 가 {raw['enob_bits']:.2f} → {clean['enob_bits']:.2f} bit "
                   f"({d:+.2f} bit) 로 회복 — 성능 저하의 주원인은 글리치입니다."
                   if d > 0.5 else
                   f"글리치 제외 전후 ENOB 차이가 {d:+.2f} bit 로 작아, 글리치보다 잡음·왜곡이 지배적입니다.")
        if clean["harmonics"]:
            h = clean["harmonics"][0]
            out.append(f"글리치 제외 스펙트럼 기준 SFDR {clean['sfdr_dbc']:.1f} dBc, "
                       f"최대 고조파 H{h['order']} {h['dbc']:.1f} dBc.")
    c = s.get("correlation")
    if c and c["events"]:
        top = next(iter(c["matched_by_log_type"]), None)
        out.append(f"글리치의 {c['event_match_rate']*100:.0f}% 가 통신 에러 직후(중앙값 {c['median_lag_ms']} ms) 발생"
                   + (f", 가장 많이 연결된 에러는 {top}." if top else "."))
    lg = s.get("log")
    if lg:
        if lg["bursts"]:
            b = lg["bursts"][0]
            out.append(f"로그에서 에러 버스트 {len(lg['bursts'])}건 탐지(첫 버스트 {b['count']}건, "
                       f"{(b['end'] - b['start']) * 1e3:.0f} ms 구간).")
        if lg["malformed"]:
            out.append(f"형식이 깨진 로그 {lg['malformed']}줄은 건너뛰고 줄 번호를 기록했습니다.")
    ev = s.get("evaluation")
    if ev:
        out.append(f"정답 대비 정밀도 {ev['precision']:.3f}, 재현율 {ev['recall']:.3f}, F1 {ev['f1']:.3f}.")
    return out


def _table(rows: list[tuple], header: tuple) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _metric_rows(s: dict) -> list[tuple]:
    raw, clean = s["spectrum"]["raw"], s["spectrum"]["clean"] or {}
    keys = [("fundamental_hz", "기본파 [Hz]"), ("signal_dbfs", "신호 레벨 [dBFS]"),
            ("snr_db", "SNR [dB]"), ("thd_dbc", "THD [dBc]"), ("sinad_db", "SINAD [dB]"),
            ("sfdr_dbc", "SFDR [dBc]"), ("enob_bits", "ENOB [bit]"),
            ("noise_floor_dbfs_per_bin", "노이즈 플로어 [dBFS/bin]"),
            ("segments_used", "사용 세그먼트")]
    return [(label, raw.get(k, ""), clean.get(k, "-")) for k, label in keys]


def write_markdown(s: dict, path: Path) -> None:
    inp, g = s["input"], s["glitches"]
    md = [
        "# ADC 덤프 분석 리포트", "",
        f"- 입력: `{inp['file']}` ({inp['bytes']:,} bytes, {inp['samples']:,} samples, "
        f"{inp['duration_s']} s @ {inp['meta']['fs']/1e6:g} MS/s, {inp['meta']['bits']}-bit)",
        f"- 처리 시간: {s['performance']['total_s']} s (분석 처리량 {s['performance']['throughput_msps']} MS/s, 그래프 제외)",
        "", "## 핵심 결론", "",
    ]
    md += [f"- {x}" for x in _findings(s)]
    md += ["", "## 글리치 요약", "",
           _table([(KIND_KO[k], v) for k, v in g["by_kind"].items()], ("종류", "건수")), "",
           f"플래그된 샘플 비율: {g['flagged_ratio_ppm']} ppm · 상세 목록은 `events.csv`", "",
           "![overview](figures/overview.png)", "", "![zoom](figures/glitch_zoom.png)", "",
           "## 스펙트럼 / 동적 성능", "",
           _table(_metric_rows(s), ("지표", "원본 전체", "글리치 제외")), "",
           "![spectrum](figures/spectrum.png)", ""]
    if "log" in s:
        lg = s["log"]
        md += ["## 통신 에러 로그", "",
               f"- {lg['lines']:,}줄 중 {lg['parsed']:,}줄 파싱, 형식 오류 {lg['malformed']}줄",
               "- 에러 유형: " + ", ".join(f"{k} {v}" for k, v in lg["errors_by_type"].items()), ""]
        if lg["malformed_examples"]:
            md += ["형식 오류 예시:", ""] + [f"- {m['line']}행: `{m['text']!r}`" for m in lg["malformed_examples"]] + [""]
        md += ["![log](figures/log_timeline.png)", ""]
    if "correlation" in s:
        c = s["correlation"]
        md += ["## 글리치 ↔ 로그 상관", "",
               f"창: 글리치 {c['window_ms']['before']} ms 전 ~ {c['window_ms']['after']} ms 후", "",
               _table([(k, v) for k, v in c["matched_by_log_type"].items()], ("연결된 로그 에러", "글리치 수")), "",
               _table([(KIND_KO[k], f"{v*100:.0f}%") for k, v in c["match_rate_by_glitch_kind"].items()],
                      ("글리치 종류", "로그 설명 비율")), ""]
    if "evaluation" in s:
        e = s["evaluation"]
        md += ["## 정답 대비 평가", "",
               _table([(k, e[k]) for k in ("truth_events", "detected_events", "true_positive",
                                          "false_positive", "missed", "precision", "recall", "f1",
                                          "kind_accuracy")], ("항목", "값")), ""]
    path.write_text("\n".join(md), encoding="utf-8")


def _img(out_dir: Path, rel: str | None) -> str:
    if not rel:
        return ""
    data = base64.b64encode((out_dir / rel).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(rel)}">'


def write_html(s: dict, out_dir: Path, path: Path) -> None:
    def tbl(rows, header):
        h = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
        b = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"

    inp, g, o = s["input"], s["glitches"], s["outputs"]
    raw = s["spectrum"]["raw"]
    clean = s["spectrum"]["clean"]  # 모든 세그먼트가 글리치와 겹치면 None
    cards = [
        ("글리치", f"{g['total']}", f"{g['rate_per_s']} /s"),
        ("ENOB 원본", f"{raw['enob_bits']:.2f} b", f"SINAD {raw['sinad_db']:.1f} dB"),
        ("ENOB 글리치 제외", f"{clean['enob_bits']:.2f} b", f"SFDR {clean['sfdr_dbc']:.1f} dBc")
        if clean else ("ENOB 글리치 제외", "N/A", "글리치 없는 세그먼트 없음"),
    ]
    if "correlation" in s:
        c = s["correlation"]
        cards.append(("로그로 설명된 글리치", f"{c['event_match_rate']*100:.0f}%",
                      f"중앙 지연 {c['median_lag_ms']} ms"))
    if "evaluation" in s:
        e = s["evaluation"]
        cards.append(("정답 대비 F1", f"{e['f1']:.3f}", f"P {e['precision']:.2f} / R {e['recall']:.2f}"))
    card_html = "".join(f'<div class="card"><div class="k">{html.escape(a)}</div>'
                        f'<div class="v">{html.escape(b)}</div><div class="s">{html.escape(c)}</div></div>'
                        for a, b, c in cards)
    sections = [
        f"<h2>핵심 결론</h2><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in _findings(s))}</ul>",
        f"<h2>캡처 개요</h2>{_img(out_dir, o.get('overview'))}{_img(out_dir, o.get('glitches'))}",
        f"<h2>스펙트럼 / 동적 성능</h2>{tbl(_metric_rows(s), ('지표', '원본 전체', '글리치 제외'))}"
        f"{_img(out_dir, o.get('spectrum'))}",
    ]
    if "log" in s:
        lg = s["log"]
        sections.append(
            f"<h2>통신 에러 로그</h2><p>{lg['lines']:,}줄 중 {lg['parsed']:,}줄 파싱, 형식 오류 {lg['malformed']}줄</p>"
            + tbl(list(lg["errors_by_source_type"].items()), ("소스:유형", "건수"))
            + _img(out_dir, o.get("log")))
    if "correlation" in s:
        c = s["correlation"]
        sections.append("<h2>글리치 ↔ 로그 상관</h2>"
                        + tbl(list(c["matched_by_log_type"].items()), ("연결된 로그 에러", "글리치 수")))
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<title>ADC 덤프 분석 리포트</title><style>
body{{font-family:-apple-system,"Segoe UI","Malgun Gothic","Noto Sans KR",sans-serif;max-width:1100px;margin:28px auto;padding:0 20px;color:#1d2433;line-height:1.55}}
h1{{font-size:24px;margin-bottom:4px}} h2{{font-size:18px;margin-top:32px;border-bottom:1px solid #e3e7ee;padding-bottom:6px}}
.meta{{color:#5b6475;font-size:13px}} .cards{{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}}
.card{{flex:1;min-width:160px;border:1px solid #e3e7ee;border-radius:10px;padding:12px 14px;background:#fafbfd}}
.k{{font-size:12px;color:#5b6475}} .v{{font-size:24px;font-weight:700;margin:2px 0}} .s{{font-size:12px;color:#5b6475}}
img{{width:100%;margin:10px 0;border:1px solid #eef0f4;border-radius:6px}}
table{{border-collapse:collapse;font-size:13px;margin:10px 0}} th,td{{border:1px solid #e3e7ee;padding:5px 10px;text-align:left}}
th{{background:#f3f5f9}}</style></head><body>
<h1>ADC 덤프 분석 리포트</h1>
<div class="meta">{html.escape(inp['file'])} · {inp['samples']:,} samples · {inp['duration_s']} s @ {inp['meta']['fs']/1e6:g} MS/s ·
{inp['meta']['bits']}-bit · 처리 {s['performance']['total_s']} s ({s['performance']['throughput_msps']} MS/s)</div>
<div class="cards">{card_html}</div>{''.join(sections)}</body></html>"""
    path.write_text(doc, encoding="utf-8")
