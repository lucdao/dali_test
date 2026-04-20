# verify_results.py
# Kiểm tra nhanh các tensor đã lưu: shape, range, NaN
#
# Cách dùng:
#   python verify_results.py --output ./results

import argparse
import os
import numpy as np


def verify(tensors_dir: str):
    files = sorted(f for f in os.listdir(tensors_dir) if f.endswith(".npy"))
    if not files:
        print("Không tìm thấy file .npy nào.")
        return

    errors = []
    for fname in files:
        t = np.load(os.path.join(tensors_dir, fname))
        issues = []
        if t.shape != (3, 112, 112):
            issues.append(f"shape={t.shape}")
        if np.isnan(t).any():
            issues.append("có NaN")
        if t.min() < -1.05 or t.max() > 1.05:
            issues.append(f"range=[{t.min():.3f},{t.max():.3f}]")

        status = "✗ " + " | ".join(issues) if issues else "✓"
        print(f"  {status}  {fname}  range=[{t.min():.3f},{t.max():.3f}]")
        if issues:
            errors.append(fname)

    print(f"\n{len(files) - len(errors)}/{len(files)} tensor hợp lệ.")
    if errors:
        print("Lỗi:", errors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./results")
    args = parser.parse_args()
    verify(os.path.join(args.output, "tensors"))


if __name__ == "__main__":
    main()
