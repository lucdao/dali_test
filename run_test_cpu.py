# run_test_cpu.py
# Test pipeline CPU offline
#
# Cách dùng:
#   python run_test_cpu.py --images ./data/images --landmarks ./data/landmarks --output ./results_cpu
#
# Đầu ra:
#   results_cpu/tensors/<n>.npy   — CHW float32 [-1, 1]
#   results_cpu/previews/<n>.jpg  — ảnh preview kiểm tra mắt

import argparse
import os
import time

from io_utils       import find_pairs, read_encoded_bytes, read_landmark, \
                           save_tensor, save_preview, prepare_output_dirs
from landmark_utils import compute_affine_matrix, matrix_to_flat
from cpu_pipeline   import FaceAlignPipelineCPU


def process_batch(pairs, pipeline, tensors_dir, previews_dir):
    encoded_list, mat_list, stems = [], [], []

    for img_path, lm_path in pairs:
        encoded_list.append(read_encoded_bytes(img_path))
        lm = read_landmark(lm_path)
        M  = compute_affine_matrix(lm)
        mat_list.append(matrix_to_flat(M))
        stems.append(os.path.splitext(os.path.basename(img_path))[0])

    tensors = pipeline.run(encoded_list, mat_list)

    for tensor, stem in zip(tensors, stems):
        save_tensor(tensor, os.path.join(tensors_dir,  stem + ".npy"))
        save_preview(tensor, os.path.join(previews_dir, stem + ".jpg"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images",    required=True)
    parser.add_argument("--landmarks", required=True)
    parser.add_argument("--output",    default="./results_cpu")
    parser.add_argument("--batch",     type=int, default=8)
    args = parser.parse_args()

    pairs = find_pairs(args.images, args.landmarks)
    tensors_dir, previews_dir = prepare_output_dirs(args.output)
    pipeline = FaceAlignPipelineCPU()

    print(f"Tìm thấy {len(pairs)} cặp | batch={args.batch} | CPU")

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
