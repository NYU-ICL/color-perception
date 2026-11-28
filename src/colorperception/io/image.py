"""Reading HDR images and simple frame geometry helpers."""

from pathlib import Path

import numpy as np
import OpenImageIO as oiio
from numpy.typing import NDArray


def read_hdr_image(path: str | Path, normalize_by: float | None = None) -> NDArray[np.float64]:
    """Read a 3-channel HDR image as linear RGB values.

    Supported formats:
        - OpenEXR (``.exr``): half or float pixel values are returned as stored.
        - TIFF (``.tif``/``.tiff``): 16-bit integer values are scaled to [0, 1];
          32-bit float values are returned as stored.

    The RGB primaries are not converted: the values are in whatever color space the
    image was saved in. Negative values are clipped to zero.

    Args:
        path: Path to the image file.
        normalize_by: If given, divide the pixel values by this positive value
            (e.g., the maximum over an image sequence) before clipping.

    Returns:
        Image of shape (H, W, 3), dtype float64.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format, channel count, or pixel type is unsupported.
        RuntimeError: If OpenImageIO cannot open the file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: '{path}'")
    extension = path.suffix.lower()
    if extension not in (".exr", ".tif", ".tiff"):
        raise ValueError(f"Unsupported HDR image format: '{extension}'")
    if normalize_by is not None and normalize_by <= 0.0:
        raise ValueError(f"'normalize_by' must be positive, got {normalize_by}.")

    image_input = oiio.ImageInput.open(str(path))
    if not image_input:
        raise RuntimeError(f"Cannot open file '{path}': {oiio.geterror()}")
    try:
        spec = image_input.spec()
        if spec.nchannels != 3:
            raise ValueError(f"Expected a 3-channel image but got {spec.nchannels} channels: '{path}'")
        if extension == ".exr":
            image = np.asarray(image_input.read_image(oiio.FLOAT), dtype=np.float64)
        elif spec.format == oiio.UINT16:
            # Read the native integer codes so that the scaling is exact
            image = np.asarray(image_input.read_image(oiio.UINT16), dtype=np.float64) / 65535.0
        elif spec.format == oiio.FLOAT:
            image = np.asarray(image_input.read_image(oiio.FLOAT), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported TIFF pixel type '{spec.format}' (expected uint16 or float): '{path}'")
    finally:
        image_input.close()

    if normalize_by is not None:
        image = image / normalize_by
    return np.clip(image, 0.0, None)


def center_crop_to_aspect(frame: NDArray, width: int, height: int) -> NDArray:
    """Crop the largest centered region of a frame that has the aspect ratio ``width:height``.

    Args:
        frame: Frame of shape (H, W, 3).
        width: Target width (only the ratio to ``height`` matters).
        height: Target height.

    Returns:
        A view of the cropped region of shape (H', W', 3).
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected a frame of shape (H, W, 3) but got {frame.shape}.")

    height_in, width_in, _ = frame.shape
    aspect_out = width / float(height)
    aspect_in = width_in / float(height_in)
    if aspect_in > aspect_out:
        # Input is wider: crop horizontally
        width_crop = int(round(height_in * aspect_out))
        height_crop = height_in
    else:
        # Input is taller: crop vertically
        width_crop = width_in
        height_crop = int(round(width_in / aspect_out))
    x0 = (width_in - width_crop) // 2
    y0 = (height_in - height_crop) // 2

    return frame[y0 : y0 + height_crop, x0 : x0 + width_crop, :]
