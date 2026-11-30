import sys
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from preprocess import MAX_SIDE, PhotoError, load_photo  # noqa: E402


def encode(im, fmt, **kw):
    buf = BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def test_exif_rotation_is_applied():
    im = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90 degrees clockwise
    out = load_photo(encode(im, "JPEG", exif=exif))
    assert out.size == (20, 40)


def test_png_alpha_flattened_on_white():
    im = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    out = load_photo(encode(im, "PNG"))
    assert out.mode == "RGB" and out.getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize("mode", ["L", "CMYK", "P"])
def test_other_modes_become_rgb(mode):
    im = Image.new("RGB", (10, 10), "blue").convert(mode)
    fmt = "JPEG" if mode in ("L", "CMYK") else "PNG"
    assert load_photo(encode(im, fmt)).mode == "RGB"


def test_large_photo_downscaled():
    out = load_photo(encode(Image.new("RGB", (4000, 3000), "green"), "JPEG"))
    assert max(out.size) == MAX_SIDE


def test_heic_supported():
    pillow_heif = pytest.importorskip("pillow_heif")
    buf = BytesIO()
    pillow_heif.from_pillow(Image.new("RGB", (32, 24), "yellow")).save(buf, quality=80)
    assert load_photo(buf.getvalue()).size == (32, 24)


def test_unsupported_type_rejected():
    with pytest.raises(PhotoError, match="Unsupported"):
        load_photo(encode(Image.new("RGB", (8, 8)), "TIFF"))


def test_non_image_rejected():
    with pytest.raises(PhotoError, match="not a readable image"):
        load_photo(b"definitely not a photo")
