# CLAUDE.md — adcscope 프로젝트 안내서

## What this is
대용량 ADC 원시 덤프(.bin)와 장비 통신 에러 로그를 함께 분석하는 Python CLI.
글리치(SPIKE / SATURATION / STUCK) 탐지 → Welch FFT·ENOB 계산 → 로그 에러와 시간 상관 → HTML 리포트.
의존성은 numpy, scipy, matplotlib 뿐이며 GPU·DB·네트워크를 쓰지 않는다.

## Commands
- 설치: `pip install -r requirements-dev.txt`
- 샘플 생성: `python -m adcscope generate --out samples --seconds 2`
- 분석: `python -m adcscope analyze samples/adc_dump.bin --log samples/comm_error.log --truth samples/ground_truth.json --out out`
- 테스트: `pytest -q` (약 4초) · 린트: `ruff check .`
- 탐지 감도 실험: `python scripts/sensitivity_sweep.py` → `docs/images/sensitivity.png`

## Structure
- `adcscope/io.py` 청크 리더 · `glitch.py` 탐지 · `spectrum.py` FFT/ENOB · `logparse.py` 로그 · `correlate.py` 상관
- `pipeline.py` 전체 흐름 · `report.py` MD/HTML · `plots.py` 그래프 · `synth.py` 합성 데이터 · `cli.py` 진입점
- `samples/` 저장소에 포함된 4 MB 샘플(seed 7) — 재생성하면 README 수치가 바뀌므로 함부로 덮어쓰지 말 것

## 규칙·컨벤션 (코드를 봐도 모르는 것)
- 시크릿: API 키·토큰은 `.env` 로만, 절대 커밋 금지 (`.gitignore` 에 포함됨)
- 커밋 메시지: Conventional Commits 타입(feat/fix/docs/refactor/test/chore) + 콜론 뒤 한국어 요약 한 줄
  - 예) `fix: 청크 경계에 걸친 STUCK 구간이 둘로 쪼개지는 문제 수정`
- 테스트: 탐지·스펙트럼 로직을 바꾸면 테스트를 갱신하고, `pytest -q` 와 `ruff check .` 통과 전에는 커밋하지 않는다
- 그래프 라벨은 영어(어떤 OS·CI 에서도 한글 글꼴 문제 없도록), 리포트 본문·CLI 메시지는 한국어
- 대용량 파일은 절대 통째로 메모리에 올리지 않는다: `AdcDump.read()` / `iter_chunks()` 만 사용

## 함정·주의사항 (실제로 겪은 것)
- 메디안 필터 잔차의 MAD 로 잡음 σ 를 구하면 기울기가 큰 사인에서 0 이 나온다 → `noise_sigma()`(2차 차분) 사용
- `np.memmap` 으로 순차 스캔하면 RSS 가 파일 크기만큼 증가(1.2 GB → 1.48 GB) → `np.fromfile(offset)` 로 읽는다
- 청크 크기를 바꿔도 결과가 같아야 한다: `tests/test_glitch.py::test_result_independent_of_chunk_size`
- 합성 글리치를 2 ms 격자에만 놓으면 1 kHz 톤과 위상이 고정된다 → 지터 추가됨
- 주 신호가 fs/200 보다 빠르면 v3(lmed) 감도가 떨어진다 → `method="auto"` 가 v2(hp)로 전환
- Windows 콘솔/파이프 출력은 cp949·cp1252 → `cli._utf8_console()` 가 UTF-8 로 재설정
