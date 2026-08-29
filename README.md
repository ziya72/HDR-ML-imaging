# HDR-ML Imaging

A simple HDR reconstruction project that uses multiple exposures to recover a high-quality image while handling motion between frames.

## Flow

```mermaid
flowchart LR
    A[Dark / Mid / Bright Exposures] --> B[Registration]
    B --> C[Train Motion Mask Model]
    C --> D[Saved Model]
    D --> E[Inference]
    E --> F[HDR Merge]
    F --> G[Output Image]
    G --> H[PSNR + SSIM Evaluation]
```

## What this project does

- Loads multi-exposure image scenes from `data/`
- Aligns exposure frames using optical flow / registration
- Trains a U-Net to predict motion masks
- Uses the mask during HDR fusion
- Generates final HDR output images
- Evaluates quality with PSNR and SSIM

## Main files

- `train.py` — training pipeline
- `infer.py` — inference pipeline
- `evaluate.py` — evaluation pipeline
- `preprocess_registration.py` — registration step
- `hdr_utils.py` — dataset, model, merge, and utility logic
- `models/best_model.pth` — trained model

## Typical usage

```bash
py -3.14 train.py --train-dir "data/kalantari/train/OUTPUT_DATASET/OUTPUT_DATASET" --val-dir "data/kalantari/test/final-test-output"

py -3.14 infer.py --input-dir "data/kalantari/test/final-test-output" --model-path "models/best_model.pth" --output-dir "outputs"

py -3.14 evaluate.py --test-dir "data/kalantari/test/final-test-output" --model-path "models/best_model.pth" --device cpu
```

## Result

The current model was evaluated on the test set and produced the following average quality:

- PSNR: 29.55 dB
- SSIM: 0.8536

This shows the model is working and producing stable HDR results, with stronger performance on easier scenes and lower performance on difficult highlight-heavy cases.

## Notes

- Keep large data/model files out of GitHub unless intentionally stored there.
- The project is structured for modular use and easy experimentation.
- The checkpoint and dataset are already available in the repo workspace.
