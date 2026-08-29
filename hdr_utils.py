import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset


def build_model() -> nn.Module:
    """Build the U-Net model used for motion mask prediction."""
    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",
        in_channels=9,
        classes=1,
        activation="sigmoid",
    )
    return model


def build_merge_model() -> nn.Module:
    """
    U-Net that outputs, at every pixel, a 3-way blend weight over the
    (dark, mid, bright) exposures instead of a single motion/no-motion
    mask. Same backbone as build_model() (MobileNetV2 encoder, 9-channel
    input) so it's just as mobile-friendly; only the output head and the
    training objective change. Weights are turned into a per-pixel
    softmax (sums to 1) by merge_with_weights(), not here, so the raw
    output stays as logits.
    """
    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",
        in_channels=9,
        classes=3,
        activation=None,
    )
    return model


def exposure_to_radiance(img, exposure_time, gamma=2.2):
    """
    Convert one gamma-encoded LDR exposure (values in [0, 1]) into a
    linear radiance estimate, the same physics build_model's classical
    hdr_merge() uses: undo the gamma curve, then divide by how long the
    shutter was open so all three exposures land on a common brightness
    scale.
    """
    if isinstance(img, torch.Tensor):
        img = img.clamp(0.0, 1.0)
    else:
        img = np.clip(img, 0.0, 1.0)
    return img ** gamma / (exposure_time + 1e-8)


def merge_with_weights(img1, img2, img3, weights, exposure_times=(1 / 64, 1 / 8, 1 / 2)):
    """
    Differentiable HDR merge for build_merge_model(): blend the 3 exposures'
    radiance estimates using per-pixel weights the network predicted,
    instead of the fixed hand-written Debevec hat-weight formula.

    img1/img2/img3: (B, 3, H, W) tensors, LDR exposures in [0, 1].
    weights: (B, 3, H, W) tensor, already softmax'd across dim=1 so the
        3 weights at every pixel sum to 1 (channel 0 -> weight for img1,
        channel 1 -> img2, channel 2 -> img3), broadcast across R/G/B.

    Returns the merged HDR image, normalized to [0, 1] the same way
    hdr_merge() does (divide by the batch-wise peak).
    """
    t1, t2, t3 = exposure_times
    hdr1 = exposure_to_radiance(img1, t1)
    hdr2 = exposure_to_radiance(img2, t2)
    hdr3 = exposure_to_radiance(img3, t3)

    w1 = weights[:, 0:1]
    w2 = weights[:, 1:2]
    w3 = weights[:, 2:3]

    merged = w1 * hdr1 + w2 * hdr2 + w3 * hdr3
    peak = merged.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    merged = (merged / peak).clamp(0.0, 1.0)
    return merged


class HDRDataset(Dataset):
    """Dataset for training motion-mask prediction on HDR scenes."""

    def __init__(self, data_dir, patch_size=128, augment=True):
        self.data_dir = str(data_dir)
        self.patch_size = patch_size
        self.augment = augment
        self.scenes = sorted(
            [d for d in os.listdir(self.data_dir)
             if os.path.isdir(os.path.join(self.data_dir, d))]
        )
        print(f"Found {len(self.scenes)} scenes in {self.data_dir}")

    def __len__(self):
        return len(self.scenes)

    def exposure_diff(self, ref, tgt):
        ref_g = ref ** (1 / 2.2)
        tgt_g = tgt ** (1 / 2.2)
        scale = ref_g.mean() / (tgt_g.mean() + 1e-6)
        tgt_n = np.clip(tgt_g * scale, 0, 1)
        return np.abs(ref_g - tgt_n).mean(axis=2)

    def random_crop(self, *arrays):
        h, w = arrays[0].shape[:2]
        ps = self.patch_size
        if h < ps or w < ps:
            raise ValueError(
                f"Patch size {ps} is larger than image size {h}x{w}."
            )
        y = np.random.randint(0, h - ps + 1)
        x = np.random.randint(0, w - ps + 1)
        return [a[y:y + ps, x:x + ps] for a in arrays]

    def augment_data(self, *arrays):
        if np.random.random() > 0.5:
            arrays = [np.fliplr(a).copy() for a in arrays]
        if np.random.random() > 0.5:
            arrays = [np.flipud(a).copy() for a in arrays]
        return arrays

    def to_tensor(self, arr):
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]
        return torch.from_numpy(arr.transpose(2, 0, 1)).float()

    def __getitem__(self, idx):
        scene_path = os.path.join(self.data_dir, self.scenes[idx])
        x_reg_path = os.path.join(scene_path, "X_registered.npy")
        x_path = os.path.join(scene_path, "X.npy")
        x_load_path = x_reg_path if os.path.exists(x_reg_path) else x_path

        X = np.load(x_load_path).astype(np.float32)
        Y = np.load(os.path.join(scene_path, "Y_log.npy")).astype(np.float32)

        img1 = X[:, :, 0:3]
        img2 = X[:, :, 3:6]
        img3 = X[:, :, 6:9]

        diff_dark = self.exposure_diff(img2, img1)
        diff_bright = self.exposure_diff(img2, img3)
        diff_max = np.maximum(diff_dark, diff_bright)

        mask = (diff_max > 0.20).astype(np.float32)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = mask[:, :, np.newaxis]

        if self.augment:
            img1, img2, img3, mask, Y = self.augment_data(
                img1, img2, img3, mask, Y
            )

        img1, img2, img3, mask, Y = self.random_crop(
            img1, img2, img3, mask, Y
        )

        X_patch = np.concatenate([img1, img2, img3], axis=2)
        return {
            "input": self.to_tensor(X_patch),
            "mask": self.to_tensor(mask),
            "hdr": self.to_tensor(Y),
            "scene": self.scenes[idx],
        }


class HDRSceneDataset(Dataset):
    """Dataset for full-scene inference and evaluation."""

    def __init__(self, data_dir, use_registered=True):
        self.data_dir = str(data_dir)
        self.use_registered = use_registered
        self.scenes = sorted(
            [d for d in os.listdir(self.data_dir)
             if os.path.isdir(os.path.join(self.data_dir, d))]
        )
        print(f"Found {len(self.scenes)} scenes in {self.data_dir}")

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        scene_path = Path(self.data_dir) / self.scenes[idx]
        return load_scene(scene_path, use_registered=self.use_registered)


def load_scene(scene_path, use_registered=True):
    scene_path = Path(scene_path)
    x_reg_path = scene_path / "X_registered.npy"
    x_path = scene_path / "X.npy"
    x_load_path = x_reg_path if use_registered and x_reg_path.exists() else x_path

    X = np.load(str(x_load_path)).astype(np.float32)
    Y = np.load(str(scene_path / "Y_log.npy")).astype(np.float32)

    img1 = X[:, :, 0:3]
    img2 = X[:, :, 3:6]
    img3 = X[:, :, 6:9]

    data = {
        "scene": scene_path.name,
        "input": X.transpose(2, 0, 1).astype(np.float32),
        "hdr": Y.astype(np.float32),
        "img1": img1,
        "img2": img2,
        "img3": img3,
        "scene_path": str(scene_path),
    }
    return data


def register_to_reference(ref_img, target_img):
    ref_u8 = (np.clip(ref_img, 0, 1) * 255).astype(np.uint8)
    target_u8 = (np.clip(target_img, 0, 1) * 255).astype(np.uint8)
    ref_gray = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY)
    tgt_gray = cv2.cvtColor(target_u8, cv2.COLOR_RGB2GRAY)

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-6)

    try:
        _, warp = cv2.findTransformECC(
            ref_gray, tgt_gray, warp, cv2.MOTION_EUCLIDEAN, criteria
        )
        h, w = ref_img.shape[:2]
        aligned = cv2.warpAffine(
            target_u8,
            warp,
            (w, h),
            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        )
        return aligned.astype(np.float32) / 255.0
    except cv2.error:
        return target_img


def register_with_optical_flow(ref_img, target_img):
    ref_u8 = (np.clip(ref_img, 0, 1) * 255).astype(np.uint8)
    target_u8 = (np.clip(target_img, 0, 1) * 255).astype(np.uint8)
    ref_gray = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY)
    tgt_gray = cv2.cvtColor(target_u8, cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        ref_gray,
        tgt_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    h, w = ref_gray.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[:, :, 0]).astype(np.float32)
    map_y = (grid_y + flow[:, :, 1]).astype(np.float32)
    aligned = cv2.remap(
        target_u8,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned.astype(np.float32) / 255.0


def register_scene(scene_path, method="optflow", force=False):
    scene_path = Path(scene_path)
    out_path = scene_path / "X_registered.npy"
    if out_path.exists() and not force:
        return out_path

    X = np.load(str(scene_path / "X.npy")).astype(np.float32)
    dark = X[:, :, 0:3]
    mid = X[:, :, 3:6]
    bright = X[:, :, 6:9]

    if method == "ecc":
        dark_reg = register_to_reference(mid, dark)
        bright_reg = register_to_reference(mid, bright)
    else:
        dark_reg = register_with_optical_flow(mid, dark)
        bright_reg = register_with_optical_flow(mid, bright)

    X_registered = np.concatenate([dark_reg, mid, bright_reg], axis=2)
    np.save(str(out_path), X_registered)
    return out_path


def blend_average_mid(img1, img2, img3, mask, threshold=0.5):
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim == 3:
        mask = mask.mean(axis=2)

    mask_bin = (mask > threshold).astype(np.float32)
    m3 = np.stack([mask_bin] * 3, axis=2)

    static = (img1 + img2 + img3) / 3.0
    result = (1.0 - m3) * static + m3 * img2
    return np.clip(result, 0.0, 1.0)


def hdr_merge(img1, img2, img3, mask, threshold=0.5, exposure_times=(1 / 64, 1 / 8, 1 / 2)):
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim == 3:
        mask = mask.mean(axis=2)

    mask_bin = (mask > threshold).astype(np.float32)
    m3 = np.stack([mask_bin] * 3, axis=2)

    # NOTE: exposure_times defaults to a fixed (1/64, 1/8, 1/2) EV bracket
    # for every scene. The real Kalantari captures vary their exposure
    # brackets per scene, and that metadata isn't preserved in this repo's
    # preprocessed X.npy files. If you can recover the true per-scene
    # values, pass them in here instead of relying on the default.
    t1, t2, t3 = exposure_times
    img1_lin = img1 ** 2.2
    img2_lin = img2 ** 2.2
    img3_lin = img3 ** 2.2
    hdr1 = img1_lin / (t1 + 1e-8)
    hdr2 = img2_lin / (t2 + 1e-8)
    hdr3 = img3_lin / (t3 + 1e-8)

    w1 = img1 * (1 - img1)
    w2 = img2 * (1 - img2)
    w3 = img3 * (1 - img3)
    w_sum = w1 + w2 + w3

    # Degenerate pixels: all three exposures are simultaneously poorly
    # exposed at once (e.g. a light source that saturates even the darkest
    # frame). Dividing by ~0 there is numerically unstable and tends to
    # dump noise into exactly the brightest, most visible highlights.
    # Fall back to whichever single exposure is closest to mid-gray
    # (least saturated) instead of an unstable weighted average.
    degenerate = w_sum < 1e-3
    hdr_weighted = (w1 * hdr1 + w2 * hdr2 + w3 * hdr3) / np.where(degenerate, 1.0, w_sum)

    dist1 = np.abs(img1 - 0.5)
    dist2 = np.abs(img2 - 0.5)
    dist3 = np.abs(img3 - 0.5)
    best_is_1 = (dist1 <= dist2) & (dist1 <= dist3)
    best_is_2 = (~best_is_1) & (dist2 <= dist3)
    fallback = np.where(best_is_1, hdr1, np.where(best_is_2, hdr2, hdr3))

    hdr_static = np.where(degenerate, fallback, hdr_weighted)
    hdr_final = (1.0 - m3) * hdr_static + m3 * hdr2
    hdr_final = np.clip(hdr_final / (hdr_final.max() + 1e-8), 0.0, 1.0)
    return hdr_final


def uint8_image(img):
    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img_u8


def save_image(path, img):
    path = str(path)
    img_u8 = uint8_image(img)
    if img_u8.ndim == 3 and img_u8.shape[2] == 3:
        img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img_u8
    cv2.imwrite(path, img_bgr)


def compute_psnr(pred, target, data_range=255.0):
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(data_range / np.sqrt(mse))


def _ssim_gray(img1, img2, data_range=255.0):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / (denominator + 1e-12)
    return float(np.mean(ssim_map))


def compute_ssim(pred, target, data_range=255.0):
    if pred.shape != target.shape:
        raise ValueError("Input images must have the same shape for SSIM.")
    if pred.ndim == 2:
        return _ssim_gray(pred, target, data_range)
    values = []
    for ch in range(pred.shape[2]):
        values.append(_ssim_gray(pred[:, :, ch], target[:, :, ch], data_range))
    return float(np.mean(values))


def setup_finetuning(model, encoder_lr=1e-5, decoder_lr=1e-4):
    optimizer = torch.optim.Adam([
        {"params": model.encoder.parameters(), "lr": encoder_lr},
        {"params": model.decoder.parameters(), "lr": decoder_lr},
        {"params": model.segmentation_head.parameters(), "lr": decoder_lr},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    return optimizer, scheduler


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        inputs = batch["input"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad()
        preds = model(inputs)
        loss = criterion(preds, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            inputs = batch["input"].to(device)
            masks = batch["mask"].to(device)
            preds = model(inputs)
            loss = criterion(preds, masks)
            total_loss += loss.item()
    return total_loss / len(loader)


def load_best_model(path, device):
    model = build_model().to(device)
    model.load_state_dict(torch.load(str(path), map_location=device))
    model.eval()
    return model


def merge_loss(model, batch, device, exposure_times=(1 / 64, 1 / 8, 1 / 2)):
    """
    Shared forward + loss computation for the end-to-end merge model
    (build_merge_model): predict per-pixel exposure weights, merge with
    them, and compare directly against the ground-truth HDR patch in the
    same log-compressed space evaluate.py scores in. Used by both
    train_epoch_merge and validate_merge so training and validation can
    never drift apart.
    """
    inputs = batch["input"].to(device)   # (B, 9, H, W) = 3 exposures concatenated
    target = batch["hdr"].to(device)     # (B, 3, H, W) ground-truth Y_log patch

    img1, img2, img3 = inputs[:, 0:3], inputs[:, 3:6], inputs[:, 6:9]

    logits = model(inputs)               # (B, 3, H, W) raw, un-normalized
    weights = torch.softmax(logits, dim=1)  # per-pixel weights over the 3 exposures, sum to 1

    merged = merge_with_weights(img1, img2, img3, weights, exposure_times=exposure_times)
    pred_log = torch.log1p(merged)
    target_log = target.clamp(0.0, 1.0)

    loss = torch.nn.functional.l1_loss(pred_log, target_log)
    return loss


def train_epoch_merge(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        loss = merge_loss(model, batch, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def validate_merge(model, loader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            loss = merge_loss(model, batch, device)
            total_loss += loss.item()
    return total_loss / len(loader)


def load_best_merge_model(path, device):
    model = build_merge_model().to(device)
    model.load_state_dict(torch.load(str(path), map_location=device))
    model.eval()
    return model
