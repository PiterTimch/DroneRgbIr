from io import BytesIO

import numpy as np
import pytest
from PIL import Image


def png(array, mode):
    stream=BytesIO(); Image.fromarray(array,mode=mode).save(stream,format="PNG"); return stream.getvalue()


@pytest.fixture
def image_pair_bytes():
    rgb=np.zeros((64,64,3),dtype=np.uint8); rgb[:]=(120,145,170)
    ir=np.full((64,64),100,dtype=np.uint8); ir[20:35,20:35]=220
    return png(rgb,"RGB"),png(ir,"L")
