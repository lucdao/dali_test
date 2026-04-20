# dali_pipeline.py
# Toàn bộ xử lý ảnh chạy trên GPU qua DALI:
#   - Decode JPEG/PNG (NVJPEG)
#   - Warp affine (align khuôn mặt)
#   - Normalize → [-1, 1]
#   - HWC → CHW

import numpy as np
import nvidia.dali as dali
import nvidia.dali.fn as fn
import nvidia.dali.types as types

OUT_SIZE = 112


class _BatchSource:
    """External source feeder cho DALI: cấp encoded bytes và matrix mỗi run."""

    def __init__(self):
        self._imgs: list = []
        self._mats: list = []

    def feed(self, encoded_imgs: list, mat_flats: list):
        self._imgs = encoded_imgs
        self._mats = mat_flats

    def get_imgs(self):
        return self._imgs

    def get_mats(self):
        return self._mats


def _make_pipeline(batch_size: int, device_id: int, source: _BatchSource):
    @dali.pipeline_def(batch_size=batch_size, num_threads=2, device_id=device_id)
    def _pipe():
        # Nhận encoded bytes (JPEG/PNG) — decode trên GPU bằng NVJPEG
        encoded = fn.external_source(
            source=source.get_imgs,
            dtype=types.UINT8,
            ndim=1,
            device="cpu",
        )
        decoded = fn.decoders.image(encoded, device="mixed", output_type=types.RGB)

        # Nhận ma trận affine flatten [6] — reshape thành [2,3] trên CPU trước warp
        mat_flat = fn.external_source(
            source=source.get_mats,
            dtype=types.FLOAT,
            ndim=1,
            device="cpu",
        )
        matrix_2x3 = fn.reshape(mat_flat, shape=[2, 3])

        # Warp affine trên GPU
        warped = fn.warp_affine(
            decoded,
            matrix=matrix_2x3,
            size=[OUT_SIZE, OUT_SIZE],
            interp_type=types.INTERP_LINEAR,
            fill_value=0,
            inverse_map=False,
        )

        # Normalize → [-1, 1] và HWC → CHW
        warped_f = fn.cast(warped, dtype=types.FLOAT)
        normed   = fn.normalize(warped_f, mean=127.5, stddev=127.5)
        return fn.transpose(normed, perm=[2, 0, 1])

    p = _pipe()
    p.build()
    return p


class FaceAlignPipeline:
    """
    Wrapper DALI pipeline dùng để test offline (không cần Triton).
    Input : list encoded bytes (JPEG/PNG), list mat_flat (6,) float32
    Output: np.ndarray [N, 3, 112, 112] float32
    """

    def __init__(self, batch_size: int = 32, device_id: int = 0):
        self.max_batch = batch_size
        self._source   = _BatchSource()
        self._pipe     = _make_pipeline(batch_size, device_id, self._source)

    def run(self, encoded_imgs: list, mat_flats: list) -> np.ndarray:
        n = len(encoded_imgs)
        assert n == len(mat_flats), "Số ảnh và số matrix phải bằng nhau"

        # Pad batch lên max_batch nếu thiếu
        pad = self.max_batch - n
        imgs_padded = encoded_imgs + [encoded_imgs[-1]] * pad
        mats_padded = mat_flats   + [mat_flats[-1]]    * pad

        self._source.feed(imgs_padded, mats_padded)
        (result,) = self._pipe.run()

        out = np.array(result.as_cpu())  # [max_batch, 3, 112, 112]
        return out[:n]