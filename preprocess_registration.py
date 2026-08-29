import argparse
from pathlib import Path

from hdr_utils import register_scene


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess HDR scenes with registration.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Path to train or test directory containing scene folders.",
    )
    parser.add_argument(
        "--method",
        choices=["optflow", "ecc"],
        default="optflow",
        help="Registration method to use.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing X_registered.npy files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    scenes = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    print(f"Found {len(scenes)} scenes in {data_dir}")
    for scene in scenes:
        out_path = register_scene(scene, method=args.method, force=args.force)
        print(f"Registered: {scene.name} -> {out_path.name}")


if __name__ == "__main__":
    main()
