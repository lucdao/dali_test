# landmark_utils.py
# Chạy trên CPU: tính ma trận affine M từ 5 landmarks → flatten [6]

import numpy as np
from skimage import transform as trans

# Toạ độ chuẩn 112x112
T112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def compute_affine_matrix(landmarks: np.ndarray) -> np.ndarray:
    """
    landmarks: (5, 2) float32 — 5 điểm (x, y) trên ảnh gốc
    return   : (2, 3) float32 — ma trận affine
    """
    tform = trans.SimilarityTransform.from_estimate(landmarks, T112)
    M = tform.params[:2].astype(np.float32)
    # Bù lệch tâm pixel CV vs DALI
    A = M[:, :2]
    M[:, 2] += (np.eye(2) - A) @ np.array([0.5, 0.5], dtype=np.float32)
    return M


def matrix_to_flat(M: np.ndarray) -> np.ndarray:
    """(2,3) → (6,) để đưa vào DALI pipeline"""
    return M.flatten()


def fake_landmarks(img_hw: tuple) -> np.ndarray:
    """Sinh landmarks giả tỉ lệ trên ảnh — dùng để test khi chưa có detector."""
    H, W = img_hw
    return np.array([
        [W * 0.35, H * 0.40],
        [W * 0.65, H * 0.40],
        [W * 0.50, H * 0.55],
        [W * 0.38, H * 0.70],
        [W * 0.62, H * 0.70],
    ], dtype=np.float32)