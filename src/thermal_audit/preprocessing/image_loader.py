from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


def load_image_pair(rgb_bytes: bytes, ir_bytes: bytes, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    try:
        with Image.open(BytesIO(rgb_bytes)) as im:
            rgb = np.asarray(im.convert("RGB").resize((size[1], size[0]), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        with Image.open(BytesIO(ir_bytes)) as im:
            ir = np.asarray(im.convert("L").resize((size[1], size[0]), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("rgb_file та ir_file мають містити валідні зображення.") from exc
    return rgb, ir
