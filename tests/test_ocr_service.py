"""OCR 검사 서비스의 판정과 이력. Tesseract 와 제품 사진 없이, 글자를 읽은 결과만 바꿔 넣는다."""
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from day10_service import service_core as core
from day10_service.api_main import app

NAME = "0637145699424_side.png"
CODE = core.load_labels()[NAME]["expected_text"].strip()


@pytest.fixture
def client(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / NAME), np.full((900, 900, 3), 200, np.uint8))
    monkeypatch.setattr(core, "PRODUCT_DIR", tmp_path)
    monkeypatch.setattr(core, "HISTORY_PATH", tmp_path / "history.json")
    return TestClient(app)


def read_as(monkeypatch, text):
    monkeypatch.setattr(core, "run_ocr", lambda processed, rules: text)


@pytest.mark.parametrize("text, decision, reasons", [
    (CODE + "\n", "OK", []),
    ("", "NG", ["NG_OCR_EMPTY", "NG_FORMAT", "NG_EXPECTED_MISMATCH"]),
    (CODE[:-1], "NG", ["NG_FORMAT", "NG_EXPECTED_MISMATCH"]),
    ("0" * 13, "NG", ["NG_EXPECTED_MISMATCH"]),      # 형식은 맞고 번호가 다른 제품
])
def test_decision_and_reasons(client, monkeypatch, text, decision, reasons):
    read_as(monkeypatch, text)
    r = client.post("/api/inspect", json={"file_name": NAME})
    assert r.status_code == 200
    assert (r.json()["final_decision"], r.json()["reasons"]) == (decision, reasons)


def test_result_is_kept_in_history(client, monkeypatch):
    read_as(monkeypatch, CODE)
    made = client.post("/api/inspect", json={"file_name": NAME}).json()
    assert client.get("/api/latest").json()["latest"]["request_id"] == made["request_id"]
    assert [h["request_id"] for h in json.loads(core.HISTORY_PATH.read_text(encoding="utf-8"))] == [made["request_id"]]


def test_unknown_sample_is_refused(client, monkeypatch):
    read_as(monkeypatch, CODE)
    assert client.post("/api/inspect", json={"file_name": "../secret.png"}).status_code == 404


def test_roi_outside_image_is_refused():
    with pytest.raises(ValueError):
        core.crop_roi(np.zeros((10, 10, 3), np.uint8), [5, 5, 20, 8])
