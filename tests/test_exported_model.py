"""
Tests with a real Teachable Machine export (see tests/data/README.md).

The other tests build small look-alike models. These load an actual export and
compare its predictions with those of TensorFlow 2.3.0, the version Google's
converter uses, so they also catch weights restored in the wrong place.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.teachable_machine import TeachableMachine

DATA = Path(__file__).parent / "data"
SIZE = 224


def _pattern(name):
    """Return a generated 224x224 RGB test image as a uint8 array."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    if name == "gradient":
        channels = [x, y, SIZE - 1 - x]
    elif name == "stripes":
        channels = [(axis // 16 % 2) * 255 for axis in (x, y, x + y)]
    elif name == "checks":
        channels = [((x // 28 + y // 28) % 2) * 255] * 3
    elif name == "red":
        channels = [np.full_like(x, value) for value in (200, 30, 30)]
    else:
        raise ValueError(name)
    return np.stack(channels, axis=-1).astype(np.uint8)


@pytest.fixture(scope="module")
def exported_model():
    """Load the exported model once for all tests in this file."""
    return TeachableMachine(
        model_path=str(DATA / "keras_model.h5"),
        labels_file_path=str(DATA / "labels.txt"),
    )


@pytest.mark.parametrize(
    "name, class_name, expected",
    [
        ("gradient", "1 Class 2", [0.444939, 0.555061]),
        ("stripes", "1 Class 2", [0.107664, 0.892336]),
        ("checks", "0 Class 1", [0.806974, 0.193026]),
        ("red", "0 Class 1", [0.829101, 0.170899]),
    ],
)
def test_predictions_match_original_tensorflow(
    exported_model, tmp_path, name, class_name, expected
):
    """The export gives the predictions it gave in the TensorFlow it was made with."""
    image_path = tmp_path / f"{name}.png"
    Image.fromarray(_pattern(name)).save(image_path)

    result = exported_model.classify_image(str(image_path))

    np.testing.assert_allclose(result["predictions"], expected, atol=1e-3)
    assert result["class_name"] == class_name
    assert result["class_confidence"] == max(result["predictions"])
