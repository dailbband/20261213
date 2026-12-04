# adcscope — 대용량 ADC 덤프·장비 에러 로그 글리치 분석기

> 인공지능특론세미나 기말 과제 · LLM 코딩 에이전트(Claude)를 활용한 전기·전자 현업 자동화 도구

기가바이트 단위의 **원시 ADC 덤프**와 같은 시간대의 **장비 통신 에러 로그**를 함께 읽어서

1. 글리치(스파이크·레일 포화·코드 정지) 구간을 찾고
2. FFT 스펙트럼으로 **SNR / THD / SFDR / ENOB** 를 계산하되, 글리치를 뺀 경우와 비교해 "성능 저하가 글리치 때문인지"를 수치로 보여주고
3. 글리치 직전에 어떤 통신 에러(SPI CRC, DMA overrun …)가 있었는지 **시간 상관**으로 원인 후보를 찾아
4. 그래프가 들어간 **HTML 리포트**와 CSV/JSON 결과를 자동으로 만듭니다.

실장비 없이도 바로 돌려볼 수 있도록 **샘플 덤프·로그·정답 파일**이 포함되어 있습니다.

![CLI 실행 화면](docs/images/cli_output.png)

---

## 1. 기획 의도

ADC 보드나 센서 모듈을 디버깅하면 "가끔 값이 튄다"는 현상을 자주 만납니다. 보통은

- 오실로스코프/로직 분석기로 수백 MB~수 GB 덤프를 받아 **눈으로 스크롤하며** 튀는 곳을 찾고
- 펌웨어 로그를 따로 열어 **타임스탬프를 손으로 맞춰 보며** 원인을 추정하고
- FFT 를 돌려 ENOB 가 떨어졌다는 건 알지만, **글리치 때문인지 아날로그 잡음 때문인지** 구분하지 못합니다.

이 도구는 이 세 작업을 명령 한 줄로 자동화합니다.

## 2. 주요 기능

| 기능 | 내용 |
|---|---|
| 대용량 스트리밍 처리 | 1 MiB 청크 + 앞뒤 4096 샘플 여유 구간으로 읽어 파일 크기와 무관하게 메모리 일정 (1.2 GB → 피크 402 MB) |
| 글리치 탐지 | SPIKE(국소 선형 예측 메디안 잔차) · SATURATION(레일 연속) · STUCK(동일 코드 반복). 청크 크기를 바꿔도 결과 동일 |
| 탐지 방식 자동 선택 | 앞부분 FFT 로 주 신호 주파수를 보고 v3(lmed) / v2(2차 차분) 중 선택 |
| 스펙트럼·동적 성능 | 스트리밍 Welch(Blackman-Harris) → 기본파·고조파·SNR·THD·SINAD·SFDR·ENOB (IEEE 1241 방식) |
| 원본 vs 글리치 제외 비교 | 글리치와 겹치는 FFT 세그먼트를 빼고 다시 계산해 ENOB 회복량 제시 |
| 로그 파싱 | 정규식 기반, 에러 유형 분류(CRC/FRAMING/PARITY/OVERRUN/TIMEOUT/NACK…), 깨진 줄은 줄 번호와 함께 보고 |
| 버스트 탐지 | 히스테리시스(높은/낮은 임계값) 기반 에러 버스트 구간 탐지 |
| 글리치↔로그 상관 | 글리치 5 ms 전~1 ms 후 에러 매칭, 지연 시간 통계, 유형별 설명 비율 |
| 리포트 | 단일 파일 HTML(그래프 내장), Markdown, `events.csv`, `summary.json` |
| CI 게이트 | `--fail-on-glitch` 지정 시 글리치가 있으면 종료 코드 3 → 생산 라인 검사 자동화에 사용 |

## 3. 실행 환경 설정

Python 3.10 이상 (Windows / macOS / Linux, CI 에서 Ubuntu·Windows × Py3.10·3.12 검증)

```bash
git clone https://github.com/<계정>/adc-glitch-analyzer.git
cd adc-glitch-analyzer

python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate

pip install -r requirements.txt        # 실행만
pip install -r requirements-dev.txt    # 테스트·린트까지
```

## 4. 구동 명령어

```bash
# (1) 포함된 샘플 분석 — 가장 먼저 해 볼 것
python -m adcscope analyze samples/adc_dump.bin --log samples/comm_error.log --truth samples/ground_truth.json --out out
#   → out/report.html 을 브라우저로 열기

# (2) 로그만 빠르게 요약
python -m adcscope logs samples/comm_error.log

# (3) 새 합성 데이터 만들기 (600 초 = 약 1.2 GB)
python -m adcscope generate --out big --seconds 600
python -m adcscope analyze big/adc_dump.bin --log big/comm_error.log --truth big/ground_truth.json --out out_big

# (4) 내 장비 덤프 분석 (메타데이터 JSON 없이 옵션으로)
python -m adcscope analyze my_capture.bin --fs 2e6 --bits 14 --dtype int16 --out out_mine

# (5) 테스트 · 린트 · 탐지 감도 실험
pytest -q
ruff check .
python scripts/sensitivity_sweep.py
```

`pip install -e .` 로 설치하면 `adcscope analyze ...` 처럼 바로 쓸 수 있습니다.

### 입력 형식

| 파일 | 형식 |
|---|---|
| 덤프 `*.bin` | 헤더 없는 리틀엔디언 샘플 배열 (`int16`/`uint16`/`int32`/`float32`) |
| 메타 `*.json` (덤프와 같은 이름) | `{"fs": 1000000, "bits": 12, "dtype": "int16", "signed": true, "start_time": "2026-11-28T14:00:00.25"}` |
| 로그 `*.log` | `2026-11-28 14:00:01.234567 [ERR ] SPI0: CRC mismatch (...)` |

### 샘플 데이터 (`samples/`)

| 파일 | 내용 |
|---|---|
| `adc_dump.bin` (4 MB) | 12-bit, 1 MS/s, 2 초. 1 kHz -1 dBFS 톤 + H2(-72 dBc)·H3(-78 dBc) + 50 kHz 스퍼 + 잡음 σ 1.1 code, 글리치 38건 주입 |
| `adc_dump.json` | 메타데이터 |
| `comm_error.log` | 131줄. 글리치 직전 SPI CRC / DMA overrun, 무관한 배경 에러, UART parity 버스트, **일부러 깨뜨린 줄 3개** |
| `ground_truth.json` | 주입한 글리치의 정확한 위치(탐지 성능 평가용) |

## 5. 실행 결과

### 샘플(2 초) 분석 결과

| 항목 | 원본 전체 | 글리치 구간 제외 |
|---|---|---|
| SNR | 32.8 dB | 61.1 dB |
| THD | -39.2 dBc | -70.8 dBc |
| SFDR | 40.6 dBc | 71.9 dBc |
| **ENOB** | **5.00 bit** | **9.78 bit** |

- 글리치 38건(SPIKE 28 / SATURATION 6 / STUCK 4), 정답 대비 **precision 1.0 · recall 1.0**
- 글리치의 **71%가 SPI0 CRC 에러 직후 약 0.66 ms** 에 발생 → 1순위 원인 후보는 SPI 링크
- UART parity 에러 버스트(41건/50 ms) 탐지, 깨진 로그 3줄 보고

| | |
|---|---|
| ![overview](docs/images/overview.png) | ![zoom](docs/images/glitch_zoom.png) |
| ![spectrum](docs/images/spectrum.png) | ![log](docs/images/log_timeline.png) |

HTML 리포트 화면:

![report](docs/images/report_html.png)

### 대용량(1.2 GB) 벤치마크

| 항목 | 값 |
|---|---|
| 입력 | 600 초, 6억 샘플, 1,200,000,000 bytes / 로그 23,273줄 |
| 처리 시간 | 98 초 (분석 처리량 6.5 MS/s, 그래프 제외) |
| 피크 메모리 | **402 MB** (memmap 사용 시 1,478 MB → 개선) |
| 정확도 | 주입 글리치 10,970건 중 precision 1.0 / recall 1.0 |
| 원인 상관 | 글리치의 82% 가 SPI0 CRC / DMA overrun 직후 |

### 탐지 감도 (v1 → v3 개선)

![sensitivity](docs/images/sensitivity.png)

1 kHz 톤 위에 진폭이 정해진 스파이크만 넣었을 때, 50% 검출 진폭이 v1 ≈ 25 code → **v3 ≈ 12 code** (잡음 σ의 약 10배)로 약 2배 좋아졌고, 모든 조건에서 오탐은 0건이었습니다.

## 6. 시스템 구조

```
                 ┌─────────────┐
 adc_dump.bin ──▶│  io.AdcDump  │  청크(1 MiB)+여유(4096) 스트리밍
 adc_dump.json   └──────┬──────┘
                        ▼
        ┌──────────────────────────────┐        ┌───────────────────┐
        │ glitch.detect                 │        │ spectrum.welch     │
        │  SPIKE / SATURATION / STUCK   │──이벤트─▶│ 원본 / 글리치 제외  │
        │  auto: lmed(v3) | hp(v2)      │        │ tone_metrics(ENOB) │
        └──────────────┬───────────────┘        └─────────┬─────────┘
                       │ 이벤트 시각                        │
 comm_error.log ─▶ logparse ─▶ correlate ◀─────────────────┘
                   (유형·버스트)  (5 ms 전 ~ 1 ms 후 매칭)
                       │
                       ▼
          pipeline ─▶ plots(PNG) + report(HTML/MD) + events.csv + summary.json
```

| 모듈 | 역할 |
|---|---|
| `adcscope/io.py` | 메타데이터, 청크 리더(`np.fromfile(offset)`) |
| `adcscope/glitch.py` | 잔차 3방식(v1 median / v2 hp / v3 lmed), 런 탐지, 병합, auto 선택 |
| `adcscope/spectrum.py` | 스트리밍 Welch, 구간 제외, SNR/THD/SINAD/SFDR/ENOB |
| `adcscope/logparse.py` | 정규식 파서, 에러 유형 분류, 히스테리시스 버스트 탐지 |
| `adcscope/correlate.py` | 글리치↔로그 시간 상관 |
| `adcscope/pipeline.py` · `report.py` · `plots.py` | 전체 흐름, 리포트, 그래프 |
| `adcscope/synth.py` · `evaluate.py` | 합성 데이터 생성기, 정답 대비 평가 |
| `tests/` | pytest 22개 (청크 경계 독립성, σ 회귀, 스펙트럼 이론값, CLI 종단 등) |
| `.github/workflows/ci.yml` | ruff + pytest + 샘플 스모크 실행, 리포트 아티팩트 업로드 |
| `CLAUDE.md` · `.claude/` | 에이전트용 프로젝트 규칙, 분석 스킬(SKILL.md), 권한 설정 |

## 7. LLM 활용 및 개발 과정 요약

개발은 Claude(코딩 에이전트)와 대화하며 진행했습니다. 자세한 내용은 [`docs/DEVLOG.md`](docs/DEVLOG.md)에 있습니다.

### 핵심 프롬프트

강의(11주차)에서 배운 "무엇을 / 사용법 / 제약 / 확인법" 4요소 구조로 지시했습니다. (단계별 지시를 재사용 가능한 형태로 정리)

```text
[무엇을] 기가바이트 단위 원시 ADC 덤프와 장비 통신 에러 로그를 파싱해서 글리치 구간을 찾고,
        NumPy·SciPy 로 FFT 스펙트럼과 파형 그래프를 자동 출력하는 CLI 를 만들어줘.
[사용법] python -m adcscope analyze <덤프.bin> --log <로그> --out <폴더>
[제약]  numpy/scipy/matplotlib 만 사용, 파일 전체를 메모리에 올리지 말 것(청크 처리),
        실장비 없이 누구나 돌릴 수 있게 정답이 있는 합성 샘플 데이터 생성기도 포함.
[확인법] 샘플로 실제 실행해서 정답 대비 precision/recall 과 그래프를 보여주고,
        청크 크기를 바꿔도 결과가 같은지 테스트로 확인해줘.
```

```text
측정값이 이상하면 숫자를 맞추려 하지 말고 원인을 먼저 찾아서 설명해줘.
고친 뒤에는 같은 문제가 다시 생기지 않도록 회귀 테스트를 추가해줘.
```

```text
탐지 결과가 항상 100% 로만 나오면 설득력이 없으니, 스파이크 진폭을 줄여 가며
어디서부터 놓치는지 검출 한계 실험을 하고 방식별로 비교 그래프를 그려줘.
```

### 문제 해결 과정 (실제로 겪은 버그 7건)

| # | 증상 | 원인 | 해결 | 검증 |
|---|---|---|---|---|
| 1 | 잡음 σ 추정값이 **0.0** | 1 kHz 사인은 샘플당 ~11.5 code 씩 단조 변화 → 메디안 필터가 수열을 그대로 보존해 잔차의 95%가 0 | 2차 차분 MAD/√6 로 σ 추정 | σ = 1.21 (이론 1.14), 회귀 테스트 추가 |
| 2 | 줌 그래프의 모든 글리치가 **사인 0점**에서 시작 | 합성기가 2 ms 격자(=1 kHz 정수 주기)에만 글리치 배치 | 격자 간격 절반 이내 무작위 지터 | 그래프로 위상 분산 확인 |
| 3 | 1.2 GB 처리 시 피크 메모리 **1.48 GB** | `np.memmap` 순차 스캔 페이지가 RSS 로 누적 | 청크마다 `np.fromfile(offset)` | 피크 402 MB, 결과 동일 |
| 4 | 작은 스파이크(≤20 code) 검출률 저조 | 메디안 잔차가 신호 기울기만큼 스파이크를 깎음(v1), 2차 차분은 2~3샘플 폭 스파이크를 절반으로 봄(v2) | **국소 선형 예측 메디안(v3)** + 정렬 네트워크로 2배 가속 | 50% 검출 진폭 25 → 12 code, 오탐 0 |
| 5 | 50 kHz 톤에서 이벤트 1개로 **전 구간이 뭉침** | 주기당 20샘플이라 기준선이 신호를 못 따라감 | 플래그 비율 0.5% 초과 시 경고 + 주파수 기반 auto 방식 선택 | 5·20 kHz 에서 P/R 1.0 |
| 6 | 글리치 없는 세그먼트가 없을 때 **HTML 생성 중 예외** | `clean` 스펙트럼이 `None` 인 경계 케이스 | N/A 카드 표시 | 50 kHz 케이스 재실행 |
| 7 | 로그 버스트 40건이 **28건으로 보고** | 50 ms 구간 경계에 걸쳐 28+12 로 쪼개지고 뒤쪽이 임계값 미달 | 슈미트 트리거식 히스테리시스(높은/낮은 임계값) | pytest 통과 |

## 8. 한계와 향후 과제

- 검증은 **합성 데이터** 기준입니다. 실제 장비 덤프에서는 `--spike-k`, `--stuck-min-run` 조정이 필요할 수 있습니다.
- 주 신호가 fs/50 이상으로 빠른 경우(주기당 50샘플 미만) 잔차 기반 탐지가 약해집니다 → 사인 피팅 잔차 방식이 향후 과제입니다.
- 스파이크가 레일 근처에서 클리핑되면 SATURATION 으로 분류됩니다(물리적으로는 맞지만 정답 라벨과 다를 수 있음).
- 로그와 덤프의 시계가 같은 기준이라고 가정합니다(시계 오프셋 자동 추정은 미구현).
- 다채널 인터리브 덤프는 아직 지원하지 않습니다.

## 9. 저장소 구성

```
adc-glitch-analyzer/
├── README.md               ← 이 문서
├── CLAUDE.md               ← 코딩 에이전트용 프로젝트 규칙
├── requirements.txt / requirements-dev.txt / pyproject.toml
├── adcscope/               ← 소스 코드
├── tests/                  ← pytest
├── scripts/sensitivity_sweep.py
├── samples/                ← 바로 실행 가능한 샘플 데이터
├── docs/DEVLOG.md          ← 개발 로그(프롬프트·디버깅 상세)
├── docs/images/            ← 결과 그래프·실행 화면
├── presentation/           ← 발표 자료 (PPTX, PDF)
├── .claude/                ← 분석 스킬(SKILL.md), 권한 설정
└── .github/workflows/ci.yml
```
