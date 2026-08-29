import argparse
from pathlib import Path

import numpy as np
import torch
from hdr_utils import HDRSceneDataset, load_best_model, hdr_merge, save_image


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on HDR scenes.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing input scenes.")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained model weights.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory to save output HDR images.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--use-registered", action="store_true", help="Use X_registered.npy when available.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_best_model(args.model_path, device)
    dataset = HDRSceneDataset(args.input_dir, use_registered=args.use_registered)

    for idx in range(len(dataset)):
        sample = dataset[idx]
        img1 = sample["img1"]
        img2 = sample["img2"]
        img3 = sample["img3"]

        inp = torch.from_numpy(sample["input"]).unsqueeze(0).to(device)
        with torch.no_grad():
            mask = model(inp).squeeze().cpu().numpy()

        result = hdr_merge(img1, img2, img3, mask, threshold=args.threshold)
        out_path = args.output_dir / f"hdr_result_{sample['scene']}.png"
        save_image(out_path, result)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
