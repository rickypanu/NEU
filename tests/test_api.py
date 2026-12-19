import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from main import CLASSES, app

client = TestClient(app)


def make_image(fmt="PNG", size=(200, 200)):
    buf = io.BytesIO()
    Image.new("L", size, color=90).save(buf, format=fmt)
    buf.seek(0)
    return buf


def test_valid_image_returns_a_known_defect():
    res = client.post("/predict", files={"file": ("steel.png", make_image(), "image/png")})
    assert res.status_code == 200
    assert res.json()["defect"] in CLASSES


def test_invalid_file_is_rejected():
    res = client.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert res.status_code == 400


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_scores_cover_every_class_and_sum_to_one(fmt):
    res = client.post("/predict", files={"file": ("steel", make_image(fmt), "image/" + fmt.lower())})
    scores = res.json()["scores"]
    assert set(scores) == set(CLASSES)
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-3)