# VisionX

**VisionX** is a PyTorch deepfake face detection pipeline combining spatial representation learning with frequency-domain artifact analysis. It provides end-to-end tooling for face extraction from video, dual-stream model training with automatic mixed precision (AMP), cross-dataset zero-shot evaluation, and inference/training GPU benchmarking.

---

## Architecture

VisionX uses a **dual-stream `DeepfakeDetector`** ([`src/models/detector.py`](src/models/detector.py)) that fuses spatial features from a `timm` vision backbone with frequency-domain features extracted via a 2D Fast Fourier Transform (FFT) branch:

```text
Input Face Crop (B x 3 x H x W)
       │
       ├──► Spatial Stream (Backbone, timm) ─────────────────────────┐
       │    e.g., efficientnet_b0 (num_classes=0)                    │
       │                                                             ├──► Concat ──► MLP Head ──► Logits (2: real / fake)
       └──► Frequency Stream (FFTBranch) ────────────────────────────┘     (Linear -> ReLU -> Dropout -> Linear)
            fft2 -> fftshift -> log(|X| + 1e-8)
            -> 3x [Conv2d(s=2) + BatchNorm + ReLU] -> AdaptiveAvgPool2d(1) -> Linear(128, 256)
```

- **Spatial Stream** ([`src/models/backbone.py`](src/models/backbone.py)): Wraps any `timm` model (default: `efficientnet_b0`, ImageNet-pretrained) with its classification head removed (`num_classes=0`).
- **Frequency Stream** ([`src/models/fft_branch.py`](src/models/fft_branch.py)): Computes the centered log-magnitude 2D FFT spectrum (`torch.fft.fft2` → `torch.fft.fftshift` → `log(|·| + 1e-8)`) to capture high-frequency synthesis and upsampling artifacts, then encodes it with a 3-layer CNN (`3 → 32 → 64 → 128`) and projects to a 256-dimensional embedding.
- **Classifier Head** ([`src/models/detector.py`](src/models/detector.py)): Concatenates spatial and frequency embeddings and classifies into binary labels (`0` = real, `1` = fake).

---

## Project Structure

```text
VisionX/
├── src/
│   ├── models/
│   │   ├── backbone.py          # timm spatial feature extractor wrapper
│   │   ├── fft_branch.py        # 2D FFT log-magnitude spectrum + CNN encoder
│   │   └── detector.py          # Dual-stream DeepfakeDetector fusion model
│   ├── pipeline/
│   │   ├── extract_faces.py     # MTCNN face crop extraction from .mp4/.avi videos
│   │   ├── dataset.py           # DeepFakeFaceDataset (deterministic train/val split & transforms)
│   │   ├── train.py             # AMP training loop, CosineAnnealingLR, checkpointing
│   │   ├── evaluate.py          # Cross-dataset zero-shot evaluation & CSV report export
│   │   ├── bench_latency.py     # CPU/GPU FP32 & FP16 inference latency benchmark
│   │   └── bench_train.py       # GPU AMP training throughput & peak VRAM benchmark
│   ├── api/                     # Reserved for inference/serving API
│   └── cuda_utils/              # Reserved for custom CUDA utilities
├── checkpoints/                 # Saved model checkpoints (.pt, gitignored)
├── data/                        # Input videos and extracted face crops (gitignored)
├── logs/                        # Training/profiling logs (gitignored)
├── results/                     # Evaluation CSV reports
├── configs/                     # Configuration files
├── scripts/                     # Helper scripts
├── tests/                       # Test suite
├── notebooks/                   # Exploratory notebooks
├── requirements.txt             # Pinned Python & CUDA 12.1 dependencies
└── constraints.txt              # NumPy < 2 constraint for PyTorch/facenet-pytorch compatibility
```

---

## Setup

### Prerequisites
- Python 3.10+ (tested with Python 3.12)
- NVIDIA GPU with CUDA 12.1 drivers recommended for training and benchmarking (face extraction, training, and evaluation fall back to CPU when CUDA is unavailable)

### Installation

```bash
git clone <repository-url>
cd VisionX

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt -c constraints.txt
```

> **Note:** `constraints.txt` pins `numpy<2` (`numpy==1.26.4` in `requirements.txt`), which is required for compatibility with `torch==2.2.2` and `facenet-pytorch==2.6.0`.

---

## Usage

Run all pipeline commands from the repository root using `python -m` so imports resolve cleanly under `src`.

### 1. Extract Face Crops from Videos

[`src/pipeline/extract_faces.py`](src/pipeline/extract_faces.py) detects faces using `MTCNN` (`facenet-pytorch`) across `.mp4` and `.avi` files, applies a 40-pixel margin around the primary face bounding box, and writes JPEG crops (`vidXXXX_frameYYYYY.jpg`).

Run extraction separately for real and fake videos so the output matches the directory layout expected by `DeepFakeFaceDataset`:

```bash
# Extract real faces
python -m src.pipeline.extract_faces \
  --video_dir data/raw/real_videos \
  --out_dir data/processed/real \
  --frame_stride 10 \
  --max_frames 30

# Extract fake faces
python -m src.pipeline.extract_faces \
  --video_dir data/raw/fake_videos \
  --out_dir data/processed/fake \
  --frame_stride 10 \
  --max_frames 30
```

| Argument | Required | Default | Description |
| --- | :---: | --- | --- |
| `--video_dir` | Yes | — | Directory containing `.mp4` or `.avi` videos |
| `--out_dir` | Yes | — | Output directory for cropped face `.jpg` files |
| `--frame_stride` | No | `10` | Sample one frame every N frames |
| `--max_frames` | No | `30` | Maximum number of face crops saved per video |

Expected dataset layout:

```text
data/processed/
├── real/
│   ├── vid0000_frame00000.jpg
│   └── ...
└── fake/
    ├── vid0000_frame00000.jpg
    └── ...
```

---

### 2. Train the Detector

[`src/pipeline/train.py`](src/pipeline/train.py) trains `DeepfakeDetector` using:
- **Split & Augmentations** ([`src/pipeline/dataset.py`](src/pipeline/dataset.py)): Deterministic `85% / 15%` train/validation split (`seed=42`), horizontal flipping and color jitter (`brightness=0.2, contrast=0.2, saturation=0.2`) for training, and ImageNet normalization.
- **Optimization**: `CrossEntropyLoss`, `AdamW` (`weight_decay=1e-4`), `CosineAnnealingLR`, and `torch.autocast` + `GradScaler` mixed precision on CUDA.
- **Checkpointing**: Saves the checkpoint with the highest validation accuracy to `<checkpoint_dir>/best_<backbone>.pt`.

```bash
python -m src.pipeline.train \
  --data_dir data/processed \
  --epochs 15 \
  --batch_size 32 \
  --lr 1e-4 \
  --image_size 224 \
  --backbone efficientnet_b0 \
  --checkpoint_dir checkpoints
```

| Argument | Required | Default | Description |
| --- | :---: | --- | --- |
| `--data_dir` | Yes | — | Dataset root containing `real/` and `fake/` folders |
| `--epochs` | No | `15` | Number of training epochs |
| `--batch_size` | No | `32` | Mini-batch size |
| `--lr` | No | `1e-4` | Initial learning rate for `AdamW` |
| `--image_size` | No | `224` | Input spatial resolution (`H x W`) |
| `--backbone` | No | `efficientnet_b0` | Any classification backbone supported by `timm` |
| `--checkpoint_dir` | No | `checkpoints` | Directory where `best_<backbone>.pt` is saved |

---

### 3. Cross-Dataset Zero-Shot Evaluation

[`src/pipeline/evaluate.py`](src/pipeline/evaluate.py) loads a trained checkpoint (e.g., trained on FaceForensics++) and evaluates it on an unseen dataset (e.g., Celeb-DF v2) with `val_fraction=1.0`. It reports `accuracy`, `precision`, `recall`, `f1`, `auc` (ROC-AUC), and the `generalization_gap` (`in_domain_val_acc - zero_shot_accuracy`).

```bash
python -m src.pipeline.evaluate \
  --checkpoint checkpoints/best_efficientnet_b0.pt \
  --data_dir data/celeb_df_crops \
  --image_size 224 \
  --batch_size 32 \
  --results_out results/generalization_report.csv
```

| Argument | Required | Default | Description |
| --- | :---: | --- | --- |
| `--checkpoint` | Yes | — | Path to trained `.pt` checkpoint |
| `--data_dir` | Yes | — | Target evaluation dataset root (`real/` and `fake/` folders) |
| `--image_size` | No | `224` | Input spatial resolution (`H x W`) |
| `--batch_size` | No | `32` | Evaluation batch size |
| `--results_out` | No | `results/generalization_report.csv` | Output CSV path for evaluation metrics |

---

### 4. Benchmarks (CUDA Required)

**Inference Latency** ([`src/pipeline/bench_latency.py`](src/pipeline/bench_latency.py)) measures `mean`, `p50`, `p95` latency (ms) and throughput (`img/s`) across CPU FP32 (`batch=1`), GPU FP32 (`batch=1`), GPU FP16 AMP (`batch=1`), and GPU FP16 AMP (`batch=16`):

```bash
python -m src.pipeline.bench_latency
```

**Training Throughput & Peak VRAM** ([`src/pipeline/bench_train.py`](src/pipeline/bench_train.py)) profiles AMP training speed (`img/s`) and peak GPU memory (`GB`) across image sizes `(224, 160)` and batch sizes `(8, 16, 32)`:

```bash
python -m src.pipeline.bench_train
```
