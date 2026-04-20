# cpu_pipeline.py
# Toàn bộ xử lý ảnh chạy trên CPU bằng OpenCV:
#   - Decode JPEG/PNG
#   - Warp affine (align khuôn mặt)
#   - Normalize → [-1, 1]
#   - HWC → CHW

import numpy as np
import cv2

OUT_SIZE = 112


class FaceAlignPipelineCPU:
    """
    CPU pipeline tương đương với FaceAlignPipeline (DALI).
    Input : list encoded bytes (JPEG/PNG), list mat_flat (6,) float32
    Output: np.ndarray [N, 3, 112, 112] float32
    """

    def _process_one(self, encoded: np.ndarray, mat_flat: np.ndarray) -> np.ndarray:
        # Decode
        img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("imdecode thất bại")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Warp affine
        M = mat_flat.reshape(2, 3)
        warped = cv2.warpAffine(img, M, (OUT_SIZE, OUT_SIZE),
                                flags=cv2.INTER_LINEAR,
                                borderValue=0)

        # Normalize → [-1, 1] và HWC → CHW
        out = (warped.astype(np.float32) - 127.5) / 127.5
        return out.transpose(2, 0, 1)

    def run(self, encoded_imgs: list, mat_flats: list) -> np.ndarray:
        assert len(encoded_imgs) == len(mat_flats)
        return np.stack([
            self._process_one(enc, mat)
            for enc, mat in zip(encoded_imgs, mat_flats)
        ])
