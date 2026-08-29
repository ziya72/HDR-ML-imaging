"""
Evaluate the end-to-end merge model (see train_e2e.py) on a test set.
Mirrors evaluate.py, using the same log-compressed comparison against
Y_log so numbers here are directly comparable to evaluate.py's output.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from hdr_utils import (
    HDRSceneDataset,
    load_best_merge_model,
    merge_with_weights,
    compute_psnr,
    compute_ssim,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the end-to-end HDR merge model.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory containing test scenes.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained merge model weights.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-registered", action="store_true", help="Use X_registered.npy when available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    model = load_best_merge_model(args.model_path, device)
    test_dataset = HDRSceneDataset(args.test_dir, use_registered=args.use_registered)

    total_psnr = []
    total_ssim = []

    print(f"{'Scene':<25} {'PSNR':>8} {'SSIM':>8}")
    print("-" * 45)
    for idx in range(len(test_dataset)):
        sample = test_dataset[idx]
        hdr = sample["hdr"]

        inp = torch.from_numpy(sample["input"]).unsqueeze(0).to(device)
        img1, img2, img3 = inp[:, 0:3], inp[:, 3:6], inp[:, 6:9]

        with torch.no_grad():
            logits = model(inp)
            weights = torch.softmax(logits, dim=1)
            merged = merge_with_weights(img1, img2, img3, weights)

        result = merged.squeeze(0).permute(1, 2, 0).cpu().numpy()
        result_log = np.log1p(result)
        gt_log = np.clip(hdr, 0, 1)

        psnr = compute_psnr(result_log, gt_log, data_range=1.0)
        ssim = compute_ssim(result_log, gt_log, data_range=1.0)

        total_psnr.append(psnr)
        total_ssim.append(ssim)
        print(f"{sample['scene']:<25} {psnr:8.2f} {ssim:8.4f}")

    print("-" * 45)
    print(f"AVERAGE{'':<19} {np.mean(total_psnr):8.2f} {np.mean(total_ssim):8.4f}")


if __name__ == "__main__":
    main()
