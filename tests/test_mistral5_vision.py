"""Mistral 5's image preprocessing, against mistral_common's ImageEncoder
rules (and OpenCV's resize, where installed)."""
from __future__ import annotations

import io

import numpy as np
import pytest

from flyweight.vision import (
    ImageInput, Mistral5ImagePreprocessor, mistral5_image_grid, mistral5_image_tokens,
    resize_bicubic_like_opencv,
)


def _mistral_common_grid(width, height, max_image=1540, token_px=28):
    """ImageEncoder._image_to_num_tokens, transcribed."""
    ratio = max(height / max_image, width / max_image)
    if ratio > 1:
        width, height = round(width / ratio), round(height / ratio)
    return (width - 1) // token_px + 1, (height - 1) // token_px + 1


@pytest.mark.parametrize("size", [(1, 1), (28, 28), (29, 28), (196, 140), (1540, 1540),
                                  (4000, 3000), (3000, 20), (777, 1999)])
def test_the_grid_is_mistral_commons(size):
    assert mistral5_image_grid(*size) == _mistral_common_grid(*size)


@pytest.mark.parametrize("size", [(4000, 3000), (1540, 1540), (3000, 20), (900, 600)])
@pytest.mark.parametrize("cap", [1, 16, 300, 1024])
def test_a_capped_grid_fits_and_keeps_the_shape(size, cap):
    columns, rows = mistral5_image_grid(*size, max_tokens=cap)
    assert columns * rows <= max(cap, 1)
    full = mistral5_image_grid(*size)
    assert columns <= full[0] and rows <= full[1]
    if cap >= 300 and columns * rows < full[0] * full[1]:
        assert columns * rows > cap * 0.75     # not shrunk further than it must be


def test_the_layout_breaks_each_row_and_ends_the_last():
    assert mistral5_image_tokens(3, 2, (10, 12, 13)) == [10, 10, 10, 12, 10, 10, 10, 13]
    assert mistral5_image_tokens(1, 1, (10, 12, 13)) == [10, 13]


@pytest.mark.parametrize("source, target", [((140, 196), (168, 224)), ((1000, 700), (644, 448)),
                                            ((97, 53), (112, 56)), ((5, 7), (28, 28)),
                                            ((40, 30), (40, 30))])
def test_the_resize_is_opencvs(source, target):
    cv2 = pytest.importorskip("cv2")
    image = np.random.default_rng(0).integers(0, 256, (*source, 3)).astype(np.float32)
    expected = cv2.resize(image, (target[1], target[0]), interpolation=cv2.INTER_CUBIC)
    assert np.abs(resize_bicubic_like_opencv(image, target[1], target[0]) - expected).max() < 1e-3


def _encode(image, format="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return ImageInput.of(buffer.getvalue())


def test_a_picture_is_resized_normalized_and_cached():
    Image = pytest.importorskip("PIL.Image")
    pixels = np.random.default_rng(1).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    picture = _encode(Image.fromarray(pixels))
    images = Mistral5ImagePreprocessor(max_tokens=64)
    prepared = images.prepare(picture)
    assert (prepared.width, prepared.height) == (84, 56)
    assert (prepared.grid_w, prepared.grid_h, prepared.tokens) == (3, 2, 6)
    values = np.frombuffer(prepared.pixels, dtype="<f4").reshape(56, 84, 3)
    resized = resize_bicubic_like_opencv(pixels.astype(np.float32), 84, 56)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    assert np.abs(values - (resized / 255 - mean) / std).max() < 1e-5
    assert images.prepare(picture) is prepared


def test_transparency_is_over_white():
    Image = pytest.importorskip("PIL.Image")
    clear = Image.new("RGBA", (28, 28), (0, 0, 0, 0))
    prepared = Mistral5ImagePreprocessor(max_tokens=4).prepare(_encode(clear))
    values = np.frombuffer(prepared.pixels, dtype="<f4").reshape(28, 28, 3)
    white = (1 - np.array([0.48145466, 0.4578275, 0.40821073])) / np.array(
        [0.26862954, 0.26130258, 0.27577711])
    assert np.abs(values - white).max() < 1e-5
