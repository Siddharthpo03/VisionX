from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class DeepFakeFaceDataset(Dataset):
    def __init__(self, root_dir, split="train", image_size=224, val_fraction=0.15, seed=42):
        self.root_dir = Path(root_dir)
        self.image_size = image_size

        real_files = sorted((self.root_dir / "real").glob("*.jpg"))
        fake_files = sorted((self.root_dir / "fake").glob("*.jpg"))

        samples = [(f, 0) for f in real_files] + [(f, 1) for f in fake_files]

        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(samples), generator=g).tolist()
        samples = [samples[i] for i in perm]
        n_val = int(len(samples) * val_fraction)
        if split == "train":
            self.samples = samples[n_val:]
        elif split == "val":
            self.samples = samples[:n_val]
        else:
            raise ValueError("Split Must Be 'Train' or Val'")

        print(f"[{split}] {len(self.samples)} samples "
              f"({sum(1 for _, l in self.samples if l == 0)} real, "
              f"{sum(1 for _, l in self.samples if l == 1)} fake)")
        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])
            ])
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)