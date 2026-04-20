# io_utils.py
# Đọc ảnh và landmark từ 2 thư mục riêng, lưu tensor (.npy) và preview (.jpg)

import os
import numpy as np
import cv2

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_pairs(images_dir: str, landmarks_dir: str) -> list[tuple[str, str]]:
    """
    Ghép cặp (ảnh, landmark) theo tên file (không phân biệt đuôi).
    Chỉ lấy những file có đủ cả 2 bên.
    """
    img_map = {
        os.path.splitext(f)[0]: os.path.join(images_dir, f)
        for f in sorted(os.listdir(images_dir))
        if os.path.splitext(f)[1].lower() in SUPPORTED
    }
    lm_map = {
        os.path.splitext(f)[0]: os.path.join(landmarks_dir, f)
        for f in sorted(os.listdir(landmarks_dir))
        if f.endswith(".npy")
    }

    common = sorted(set(img_map) & set(lm_map))
    if not common:
        raise FileNotFoundError(
            f"Không tìm thấy cặp ảnh-landmark nào khớp tên.\n"
            f"  images   : {images_dir}\n"
            f"  landmarks: {landmarks_dir}"
        )

    missing_lm  = sorted(set(img_map) - set(lm_map))
    missing_img = sorted(set(lm_map)  - set(img_map))
    if missing_lm:
        print(f"[warn] {len(missing_lm)} ảnh không có landmark, bỏ qua: {missing_lm[:5]}")
    if missing_img:
        print(f"[warn] {len(missing_img)} landmark không có ảnh, bỏ qua: {missing_img[:5]}")

    return [(img_map[k], lm_map[k]) for k in common]


def read_encoded_bytes(path: str) -> np.ndarray:
    """Đọc file ảnh thành 1-D uint8 encoded bytes (không decode, để DALI decode trên GPU)."""
    with open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8)


def read_landmark(path: str) -> np.ndarray:
    """Đọc file .npy landmark, trả về (5, 2) float32."""
    lm = np.load(path)
    assert lm.shape == (5, 2), f"Landmark phải có shape (5,2), got {lm.shape}: {path}"
    return lm.astype(np.float32)


def save_tensor(tensor: np.ndarray, path: str):
    np.save(path, tensor)


def save_preview(tensor_chw: np.ndarray, path: str):
    """CHW float32 [-1,1] → HWC uint8 BGR → lưu ảnh."""
    hwc = tensor_chw.transpose(1, 2, 0)
    hwc = (hwc * 127.5 + 127.5).clip(0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR))


def prepare_output_dirs(base: str) -> tuple[str, str]:
    tensors_dir  = os.path.join(base, "tensors")
    previews_dir = os.path.join(base, "previews")
    os.makedirs(tensors_dir,  exist_ok=True)
    os.makedirs(previews_dir, exist_ok=True)
    return tensors_dir, previews_dir