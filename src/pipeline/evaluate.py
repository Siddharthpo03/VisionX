import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.pipeline.dataset import DeepFakeFaceDataset
from src.models.detector import DeepfakeDetector


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )
    auc = roc_auc_score(all_labels, all_probs)

    return {"accuracy": acc, "precision": precision, "recall": recall,
            "f1": f1, "auc": auc}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Model trained on FaceForensics++")
    parser.add_argument("--data_dir", required=True,
                        help="Celeb-DF v2 crops dir (real/ and fake/ subfolders)")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--results_out", default="results/generalization_report.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.checkpoint, map_location=device)
    backbone = checkpoint["backbone"]
    print(f"Loaded checkpoint: backbone={backbone}, "
          f"in-domain val_acc={checkpoint['val_acc']:.4f}")

    model = DeepfakeDetector(backbone_name=backbone, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_ds = DeepFakeFaceDataset(args.data_dir, split="val", image_size=args.image_size,
                                  val_fraction=1.0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=4)

    metrics = evaluate(model, test_loader, device)

    print("\n=== Zero-shot results (trained on FF++, tested on Celeb-DF v2) ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    gap = checkpoint["val_acc"] - metrics["accuracy"]
    print(f"\nGeneralization gap (in-domain acc - zero-shot acc): {gap:.4f}")

    out_path = Path(args.results_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("metric,value\n")
        f.write(f"in_domain_val_acc,{checkpoint['val_acc']:.4f}\n")
        for k, v in metrics.items():
            f.write(f"zero_shot_{k},{v:.4f}\n")
        f.write(f"generalization_gap,{gap:.4f}\n")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()