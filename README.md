# Machine Vision Pipeline

제조 라인 외관 검사를 카메라 입력부터 판정 화면까지 구현한 파이프라인입니다.
규칙 기반 비전으로 시작해 OCR, 이상 탐지, 소량 데이터 검사로 넓혔고, 단계마다 **기준을 고정한 뒤 처음 보는 데이터로 평가**했습니다.

`OpenCV` `PyTorch` `Tesseract` `FastAPI`

## 결과

| 검사 | 방법 | 평가 데이터 | 결과 |
|---|---|---|---|
| 병 이상 탐지 | ResNet-18 `layer3` 특징 거리 | MVTec AD bottle 83장 | **정확도 92.8%** · 정밀도 96.7% · 재현율 93.7% |
| 이상 탐지 (정상 1장) | One-shot | 20장 | 정확도 85% · 오탐 1 · 미검출 2 |
| 이상 탐지 (정상 5 + 불량 5장) | Few-shot | 20장 | 정확도 90% · 오탐 0 · 미검출 2 |
| 제조번호 판독 | ROI + Tesseract + 정규식 | 13자리 SN 6장 | 6 / 6 일치 |
| 병뚜껑 유무 | 이진화 · 모폴로지 · 윤곽선 면적비 | 새로 찍은 4장 | 4 / 4 일치 |
| 로고 정합 | SIFT + 호모그래피 | 처음 보는 6장 | **정확도 50%** · 오탐 3 · 미검출 0 |

표본이 작은 항목은 성능 지표가 아니라 동작 확인으로 봐야 합니다.

## 구조

```mermaid
flowchart LR
    I["이미지 · 영상<br/>IP Webcam"] --> R["ROI"] --> P["전처리"]
    P --> A["규칙 검사<br/>윤곽선 · SIFT"]
    P --> B["OCR"]
    P --> C["이상 탐지<br/>ResNet-18"]
    A & B & C --> J["OK / NG + 사유"]
    J --> S["FastAPI"] --> W["대시보드<br/>이력 · 통계"]
```

검사 로직(`service_core.py`)과 HTTP 계층(`api_main.py`)을 나눴습니다. 판정에는 항상 **사유와 규칙 버전**이 함께 남습니다.

## 배운 것

**기준 데이터에 없는 조건에서 무너진다.**
로고 검사는 기준을 정한 12장에서 91.7%였지만 새 사진에서는 50%였습니다. 불량은 모두 잡았지만, 비닐 반사가 있는 정상 3장을 불량으로 판정했습니다. Test 결과를 보고 기준을 다시 맞추지 않고 그대로 기록했습니다.

**조명만 바뀌어도 이상 탐지는 멈춘다.**
평균 밝기를 137.7에서 89.3으로 낮추자 정상 이미지의 오탐률이 10%에서 100%가 됐습니다. 모델보다 촬영 조건을 고정하고 감시하는 일이 먼저입니다.

**결합은 공짜가 아니다.**
One-shot과 Few-shot을 OR로 묶으면 미검출이 줄고 오탐이 늘었습니다(90%). AND는 그 반대였습니다(85%). 무엇을 줄일지 정한 뒤에 골라야 합니다.

**전처리는 많을수록 좋은 것이 아니다.**
OCR은 원본과 회색조에서 성공했고, Otsu 이진화를 거치면 오히려 숫자를 틀렸습니다. 흐림 · 기울기 · 반사에서는 어떤 조합도 읽지 못했습니다.

## 실행

```bash
git clone https://github.com/wlgptjd333/machine-vision-pipeline.git
cd machine-vision-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

검사 대시보드 (Tesseract 필요):

```bash
uvicorn day10_service.api_main:app --host 127.0.0.1 --port 8010
```

실시간 병뚜껑 검사 (휴대폰 IP Webcam):

```bash
python -m uvicorn src.fastapi_cap_app:app --host 127.0.0.1 --port 8000
```

카메라 없이 검사 로직과 API 확인:

```bash
python -m pytest tests/test_inspector.py -q
```

샘플 이미지와 데이터셋은 저장소에 없습니다. 이상 탐지에는 [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)의 bottle이 필요합니다.

## 코드 안내

`src/`의 스크립트는 번호 순서대로 실행합니다. 앞 단계가 고정한 기준(`configs/`)을 다음 단계가 읽습니다.

| 번호 | 단계 | 기록 |
|---|---|---|
| `00`–`08` | 입력과 ROI | [검사 문제 정의](reports/day01_problem_definition.md) |
| `09`–`17` | 전처리 비교 | [전처리 선택](reports/day02_preprocess_reason.md) |
| `18`–`23` | 규칙 기반 판정 | [규칙 분석](reports/day03_rule_analysis.md) |
| `24`–`32` | 위치 찾기: Template · ORB · SIFT | [방법 선택](reports/day04_method_selection.md) |
| `33`–`39` | 기준 고정과 평가 | [평가 결과](reports/day05_test_metrics.md) |
| `40`–`49` | OCR | [평가](reports/day06_ocr_metrics.md) · [실패 분석](reports/day06_failure_analysis.md) |
| `50`–`61` | 이상 탐지 | [평가](reports/day07_test_metrics.md) · [실패 분석](reports/day07_failure_analysis.md) |
| `62`–`69` | 소량 데이터 검사 · 결함 합성 | [데이터 구성](reports/day08_dataset_summary.md) |
| `70`–`79` | 재현성 · 드리프트 · 결합 판정 | [분석](reports/day09/day09_analysis.md) |
| `80`–`82` | 검사 서비스 (`day10_service/`) | [구조](reports/day10/portfolio_architecture.md) |

`39`, `49`, `day09_mini_drift.py`는 틀만 있고 아직 구현하지 않았습니다.
스크립트 대부분은 외부 예제 코드를 바탕으로 했고, 병뚜껑 기준 이미지도 제공받은 예제입니다.
