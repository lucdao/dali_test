# run_test.py
# Test toàn pipeline offline (không cần Triton)
#
# Cách dùng:
#   python run_test.py --images ./data/images --landmarks ./data/landmarks --output ./results
#
# Cấu trúc thư mục đầu vào:
#   data/
#   ├── images/      ← 000001.jpg, 000002.jpg, ...
#   └── landmarks/   ← 000001.npy, 000002.npy, ...  (shape 5,2 float32)
#
# Đầu ra:
#   results/tensors/<name>.npy   — CHW float32 [-1, 1]
#   results/previews/<name>.jpg  — ảnh preview kiểm tra mắt

import argparse
import os
import time

from io_utils       import find_pairs, read_encoded_bytes, read_landmark, \
                           save_tensor, save_preview, prepare_output_dirs
from landmark_utils import compute_affine_matrix, matrix_to_flat
from dali_pipeline  import FaceAlignPipeline


def process_batch(pairs: list[tuple[str, str]], pipeline: FaceAlignPipeline,
                  tensors_dir: str, previews_dir: str):
    encoded_list, mat_list, stems = [], [], []

    for img_path, lm_path in pairs:
        encoded_list.append(read_encoded_bytes(img_path))

        lm = read_landmark(lm_path)              # (5,2) — đọc từ file .npy
        M  = compute_affine_matrix(lm)           # CPU
        mat_list.append(matrix_to_flat(M))

        stems.append(os.path.splitext(os.path.basename(img_path))[0])

    # GPU: decode NVJPEG + warp affine + normalize + CHW
    tensors = pipeline.run(encoded_list, mat_list)

    for tensor, stem in zip(tensors, stems):
        save_tensor(tensor, os.path.join(tensors_dir,  stem + ".npy"))
        save_preview(tensor, os.path.join(previews_dir, stem + ".jpg"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images",    required=True, help="Thư mục chứa ảnh")
    parser.add_argument("--landmarks", required=True, help="Thư mục chứa file .npy landmark")
    parser.add_argument("--output",    default="./results")
    parser.add_argument("--batch",     type=int, default=32)
    parser.add_argument("--device",    type=int, default=0)
    args = parser.parse_args()

    pairs = find_pairs(args.images, args.landmarks)
    tensors_dir, previews_dir = prepare_output_dirs(args.output)
    pipeline = FaceAlignPipeline(batch_size=args.batch, device_id=args.device)

    print(f"Tìm thấy {len(pairs)} cặp | batch={args.batch} | GPU={args.device}")

    t0, total = time.perf_counter(), 0
    for i in range(0, len(pairs), args.batch):
        batch = pairs[i : i + args.batch]
        process_batch(batch, pipeline, tensors_dir, previews_dir)
        total += len(batch)

    elapsed = time.perf_counter() - t0
    print(f"\nHoàn tất {total} ảnh trong {elapsed:.2f}s ({total/elapsed:.1f} ảnh/s)")
    print(f"Tensor  → {tensors_dir}")
    print(f"Preview → {previews_dir}")


if __name__ == "__main__":
    main()