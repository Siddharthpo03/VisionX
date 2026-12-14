"""
PyTorch Dataset over the manifest written by extract_faces.py.

Splits come from the manifest (official FF++ video-level splits, or the
Celeb-DF v2 test list), so frames of one video never appear in two splits.
Labels: 0 = real, 1 = fake.
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(train, image_size):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class DeepfakeFaceDataset(Dataset):
    def __init__(self, manifest, split="train", image_size=224, methods=None,
                 augment=None, return_video=False):
        """
        manifest:     path to manifest.csv, or the folder that contains it
        split:        'train', 'val' or 'test'
        methods:      keep only these FAKE methods (real videos are always kept);
                      used for leave-one-generator-out. None = all methods.
        augment:      training augmentation on/off (default: on for split='train')
        return_video: also return a video index, for video-level scores
        """
        manifest = Path(manifest)
        if manifest.is_dir():
            manifest = manifest / "manifest.csv"
        self.root = manifest.parent

        with open(manifest) as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        if methods is not None:
            keep = set(methods)
            rows = [r for r in rows if r["label"] == "0" or r["method"] in keep]
        if not rows:
            raise ValueError(f"No samples for split='{split}' methods={methods} in {manifest}")

        self.samples = [(self.root / r["path"], int(r["label"]), r["video_id"]) for r in rows]
        self.labels = [label for _, label, _ in self.samples]
        self.video_ids = sorted({vid for _, _, vid in self.samples})
        self.video_to_idx = {vid: i for i, vid in enumerate(self.video_ids)}
        self.video_labels = {vid: label for _, label, vid in self.samples}

        use_aug = (split == "train") if augment is None else augment
        self.transform = build_transform(use_aug, image_size)
        self.return_video = return_video

        n_real, n_fake = self.labels.count(0), self.labels.count(1)
        print(f"[{split}] {len(self.samples)} frames from {len(self.video_ids)} videos "
              f"({n_real} real, {n_fake} fake)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, vid = self.samples[idx]
        image = self.transform(Image.open(path).convert("RGB"))
        label = torch.tensor(label, dtype=torch.long)
        if self.return_video:
            return image, label, self.video_to_idx[vid]
        return image, label

    def sample_weights(self):
        """Weights for WeightedRandomSampler so real and fake frames are drawn equally often."""
        n_real, n_fake = self.labels.count(0), self.labels.count(1)
        weight = {0: 1.0 / max(n_real, 1), 1: 1.0 / max(n_fake, 1)}
        return torch.tensor([weight[label] for label in self.labels], dtype=torch.double)


# keep the old capitalisation working
DeepFakeFaceDataset = DeepfakeFaceDataset