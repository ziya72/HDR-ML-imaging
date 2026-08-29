"""
Run inference with the end-to-end merge model (see train_e2e.py).
Mirrors infer.py, but the model directly predicts blend weights instead
of a motion mask, and merge_with_weights (not hdr_merge) does the
combining.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from hdr_utils import HDRSceneDataset, load_best_merge_model, merge_with_weights, save_image


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with the end-to-end HDR merge model.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing input scenes.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained merge model weights.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory to save output HDR images.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use-registered", action="store_true", help="Use X_registered.npy when available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_best_merge_model(args.model_path, device)
    dataset = HDRSceneDataset(args.input_dir, use_registered=args.use_registered)

    for idx in range(len(dataset)):
        sample = dataset[idx]
        inp = torch.from_numpy(sample["input"]).unsqueeze(0).to(device)
        img1, img2, img3 = inp[:, 0:3], inp[:, 3:6], inp[:, 6:9]

        with torch.no_grad():
            logits = model(inp)
            weights = torch.softmax(logits, dim=1)
            merged = merge_with_weights(img1, img2, img3, weights)

        result = merged.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out_path = args.output_dir / f"hdr_e2e_result_{sample['scene']}.png"
        save_image(out_path, result)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
