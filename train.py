import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from hdr_utils import (
    HDRDataset,
    build_model,
    setup_finetuning,
    train_epoch,
    validate,
    load_best_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train HDR motion-mask U-Net.")
    parser.add_argument("--train-dir", type=Path, required=True, help="Training dataset directory.")
    parser.add_argument("--val-dir", type=Path, required=True, help="Validation dataset directory.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--decoder-lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("models/checkpoints"))
    parser.add_argument("--best-model", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Where to save loss_curve.png.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    train_dataset = HDRDataset(args.train_dir, patch_size=args.patch_size, augment=True)
    val_dataset = HDRDataset(args.val_dir, patch_size=args.patch_size, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = build_model().to(device)
    optimizer, scheduler = setup_finetuning(
        model, encoder_lr=args.encoder_lr, decoder_lr=args.decoder_lr
    )
    criterion = torch.nn.BCELoss()

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint_dir / "last_checkpoint.pth"
    best_path = args.best_model

    start_epoch = 1
    best_loss = float("inf")
    train_losses = []
    val_losses = []

    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint["best_loss"]
        train_losses = checkpoint["train_losses"]
        val_losses = checkpoint["val_losses"]
        print(f"Resuming training from epoch {checkpoint['epoch']}")
    else:
        print("Starting fresh training")

    print(f"Device: {device}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        status = ""
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_path)
            status = "best"

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_loss": best_loss,
                "train_losses": train_losses,
                "val_losses": val_losses,
            },
            checkpoint_path,
        )

        print(f"Epoch {epoch:03d}: train={train_loss:.4f} val={val_loss:.4f} {status}")

    print(f"Best validation loss: {best_loss:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.title("Fine-tuning Loss Curves")
    plt.legend()
    plt.tight_layout()
    loss_curve_path = args.output_dir / "loss_curve.png"
    plt.savefig(loss_curve_path)
    print(f"Saved loss curve to {loss_curve_path}")


if __name__ == "__main__":
    main()
