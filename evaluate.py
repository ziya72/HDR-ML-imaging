import argparse
from pathlib import Path

import numpy as np
import torch
from hdr_utils import HDRSceneDataset, load_best_model, hdr_merge, compute_psnr, compute_ssim


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate HDR motion-mask model.")
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory containing test scenes.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained model weights.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask threshold for motion decisions.")
    parser.add_argument("--use-registered", action="store_true", help="Use X_registered.npy when available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    model = load_best_model(args.model_path, device)
    test_dataset = HDRSceneDataset(args.test_dir, use_registered=args.use_registered)

    total_psnr = []
    total_ssim = []

    print(f"{'Scene':<25} {'PSNR':>8} {'SSIM':>8}")
    print("-" * 45)
    for idx in range(len(test_dataset)):
        sample = test_dataset[idx]
        img1 = sample["img1"]
        img2 = sample["img2"]
        img3 = sample["img3"]
        hdr = sample["hdr"]

        inp = torch.from_numpy(sample["input"]).unsqueeze(0).to(device)
        with torch.no_grad():
            mask = model(inp).squeeze().cpu().numpy()

        # Use the same Debevec-weighted merge infer.py writes to disk, not the
        # plain average — otherwise this script scores a different pipeline
        # than the one that actually produces your outputs.
        result = hdr_merge(img1, img2, img3, mask, threshold=args.threshold)

        # Y_log ground truth is stored in log(1 + linear-HDR) space, so the
        # merged result must be log-compressed the same way before comparing
        # (this matches the notebook's validated evaluate_psnr_final).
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
