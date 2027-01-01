# Machine Vision Pipeline

> 보관한 저장소. 이후 작업은 [vision-ai-lab](https://github.com/wlgptjd333/vision-ai-lab/tree/main/subject09_machinevision/rule_based)에서 이어진다.

제조 라인 외관 검사를 OpenCV 규칙에서 시작해 특징점, OCR, 이상 탐지, Few-shot, 웹 서비스까지 단계별로 구현하고 비교. **기준값을 고정한 뒤 평가하고, 실패 원인까지 기록.**

[결과](#결과) · [검사 서비스](#검사-서비스) · [방법별 정리](#방법별-정리) · [실행](#실행)

## 결과

| 검사 | 방법 | 평가 | 결과 |
|---|---|---|---|
| 병 이상 탐지 | ResNet-18 특징 + 정상 기준 거리 | MVTec AD bottle 83장 | Accuracy **0.928**, Precision **0.967**, Recall **0.937** |
| 인쇄 일련번호 | Tesseract OCR + 형식 검증 | 6장 | 문자 6 / 6, 판정 6 / 6 |
| 적은 데이터 분류 | One-shot → Few-shot | 같은 이미지 20장 | 85% → **90%** |
| 병뚜껑 유무 | Contour 면적비 규칙 | 새 촬영 4장 | 4 / 4 |
| 로고 정합 | SIFT + Homography 규칙 | Test 6장 | Calibration 91.7% → Test **50%** |

로고 검사는 실패한 결과다. 불량 3장은 모두 잡았지만 정상 3장도 불량으로 판정했다. 비닐 반사가 로고 근처까지 퍼져 Inlier Ratio가 기준 아래로 떨어진 것이 원인으로 보이고, 기준을 정한 12장에는 이런 조건이 거의 없었다. **Test를 보고 기준값을 다시 맞추지는 않았다.** 그러면 Test가 더 이상 처음 보는 데이터가 아니기 때문이다.

평가 이미지 수가 적어 비율보다 실패 사례를 중심으로 봐야 한다.

## 흐름

```mermaid
flowchart LR
    A["이미지 · IP Webcam"] --> B["ROI · 전처리"]
    B --> C["규칙<br/>Contour · SIFT"]
    B --> D["OCR<br/>Tesseract"]
    B --> E["딥러닝<br/>이상 탐지 · Few-shot"]
    C --> F["기준값 고정<br/>configs/*.json"]
    D --> F
    E --> F
    F --> G["판정 + NG 이유"]
    G --> H["FastAPI<br/>대시보드 · 이력"]
```

기준값은 코드가 아니라 버전이 붙은 설정 파일([`configs/`](configs/))에 둔다. 판정에는 OK / NG와 함께 이유(`LOW_INLIER_RATIO` 등)를 남긴다.

## 검사 서비스

**OCR 검사 대시보드**: 검사 결과, NG 이유, 이력과 통계를 보여 준다.

```bash
uvicorn day10_service.api_main:app --host 127.0.0.1 --port 8010
```

`GET /api/health` · `GET /api/samples` · `POST /api/inspect` · `GET /api/latest` · `GET /api/history` · `GET /api/stats`

**실시간 병뚜껑 검사**: 휴대폰 카메라(IP Webcam) 영상에서 마우스로 ROI를 고르면 OK / NG / CHECK를 바로 표시한다.

```bash
python -m uvicorn src.fastapi_cap_app:app --host 127.0.0.1 --port 8000
```

## 방법별 정리

<details>
<summary><b>전처리와 규칙</b>: 필요한 전처리만 고르기</summary>
<br/>

- 점 노이즈에는 Median 3, 이진화 전에는 Gaussian + Otsu가 가장 깨끗했다. CLAHE는 배경 질감까지 강조해 조각이 늘었다.
- 흰 뚜껑과 회색 배경처럼 밝기가 겹치는 사진은 어떤 전처리로도 분리되지 않았다. 화질이 아니라 촬영 조건 문제라 전처리를 쓰지 않았다.
- 병뚜껑 면적비 기준값은 촬영 세트에 따라 0.560과 0.361로 달라졌다. 촬영 조건이 바뀌면 기준값도 다시 정해야 한다.

기록: [전처리](reports/day02_preprocess_reason.md) · [규칙](reports/day03_rule_analysis.md)

</details>

<details>
<summary><b>로고 위치 찾기</b>: Template, ORB, SIFT 비교</summary>
<br/>

| 조건 | Template Score | ORB Match | SIFT Match | Inlier Ratio |
|---|---:|---:|---:|---:|
| 원본 | 0.9997 | 276 | 615 | 0.989 |
| 이동 | 0.4534 (위치 틀림) | 245 | 596 | 0.995 |
| 15° 회전 | 0.4750 (위치 틀림) | 232 | 458 | 0.974 |
| 90% 크기 | 0.6240 | 156 | 413 | 0.976 |

Template Matching은 원본 상태에서만 정확했고, SIFT + RANSAC + Homography는 네 조건에서 모두 위치를 찾아 이 방법을 골랐다.

기록: [방법 선택](reports/day04_method_selection.md) · [Test 결과](reports/day05_test_metrics.md)

</details>

<details>
<summary><b>OCR</b>: 문자를 맞게 읽는 것과 제품이 정상인 것은 다른 문제</summary>
<br/>

- 고정한 규칙: PSM 7, 숫자만 허용, 13자리 형식, 기대값과 비교
- 원본, Gray, CLAHE는 성공했고 Otsu는 글자를 잘못 읽었다.
- 환경을 바꾼 시험에서는 저대비만 통과하고 Blur, 기울기, 반사에서 실패했다.

기록: [지표](reports/day06_ocr_metrics.md) · [실패 분석](reports/day06_failure_analysis.md)

</details>

<details>
<summary><b>이상 탐지와 Few-shot</b>: 불량 데이터가 적을 때</summary>
<br/>

- 정상 167장의 ResNet-18 layer3 특징 평균을 기준으로 삼고, 정상 Validation 42장의 95 백분위수를 기준값으로 정했다.
- Test에서 TP 59, TN 18, FP 2, FN 4. 어둡게, 밝게, 옮긴 정상 이미지는 불량으로 잘못 판정했다.
- One-shot(FP 1, FN 2)에서 Few-shot(FP 0, FN 2)으로 오탐은 줄었지만 놓친 불량 수는 같았다.
- 두 방법을 OR로 묶으면 0.90, AND로 묶으면 0.85였다. 결합은 FP와 FN을 맞바꾸는 선택이었다.
- 밝기가 137.7에서 89.3으로 떨어지면 정상 오탐률이 0.10에서 1.00으로 올랐다. 운영에서는 입력 분포를 감시해야 한다.

기록: [이상 탐지](reports/day07_test_metrics.md) · [실패 분석](reports/day07_failure_analysis.md) · [드리프트와 결합](reports/day09/day09_analysis.md)

</details>

## 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

테스트는 병뚜껑 규칙과 OCR 서비스의 판정 · 이유 · 이력을 본다. 인공 이미지와 정해 둔 글자를 쓰므로 카메라, Tesseract, 모델이 없어도 돈다.

OCR에는 Tesseract가 따로 필요하다. 이미지와 데이터셋은 저장소에 없다. MVTec AD는 공식 사이트에서 받는다.

```text
src/             00~82 단계별 스크립트와 공통 모듈
configs/         고정한 기준값 (JSON)
reports/         측정값, 판단 근거, 실패 분석
day10_service/   OCR 검사 API와 대시보드
web/             실시간 병뚜껑 검사 화면
```

<sub>일부 예제 코드, 샘플 이미지, ROI 좌표는 참고 자료를 바탕으로 했다. 파일별 내용은 <code>src/</code>의 번호 순서를 따른다.</sub>
