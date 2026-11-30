"""A1: turn any photo a user uploads or takes into a clean RGB image for the model.

Handles phone-camera rotation (EXIF), iPhone HEIC files, PNGs with transparency,
grayscale/CMYK/palette images, and very large photos. Anything else is rejected
with a message the app can show as is.
"""
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()  # lets PIL open .heic/.heif
except ImportError:  # app still works for JPEG/PNG without it
    pass

SUPPORTED = {"JPEG", "PNG", "WEBP", "BMP", "HEIF", "MPO"}  # MPO = some phone JPEGs
MAX_SIDE = 1024  # downscale big camera photos before the model's own resize
MAX_PIXELS = 50_000_000  # refuse decompression-bomb sized files


class PhotoError(ValueError):
    """A photo the app cannot use; str(e) is safe to show to the user."""


def load_photo(source):
    """Open a path, bytes, file object or PIL image and return an RGB PIL image."""
    if isinstance(source, Image.Image):
        im = source
    else:
        if isinstance(source, (bytes, bytearray)):
            source = BytesIO(source)
        try:
            im = Image.open(source)
            fmt = im.format
            if fmt not in SUPPORTED:
                raise PhotoError(f"Unsupported file type ({fmt}). Please use a JPG, PNG, WEBP or HEIC photo.")
            if im.width * im.height > MAX_PIXELS:
                raise PhotoError("This image is too large. Please use a normal phone photo.")
            im.load()
        except (UnidentifiedImageError, OSError) as e:
            raise PhotoError("This file is not a readable image.") from e
    return to_rgb(im)


def to_rgb(im):
    """Fix rotation, flatten transparency onto white, convert to RGB, cap the long side."""
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im
