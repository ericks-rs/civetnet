import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from civetnet import CLASSES, IMAGE_SIZE, load_checkpoint, normalization
from data import DocumentImages, build_cache, list_split

UNRECOGNIZED = CLASSES.index("Unrecognized")


def scores(prob, y):
    p = prob.argmax(1)
    target = y != UNRECOGNIZED
    return {"accuracy": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
            "errors": int((p != y).sum()),
            "false_rejection": int((p[target] == UNRECOGNIZED).sum()),
            "misassignment": int(((p[target] != y[target]) & (p[target] != UNRECOGNIZED)).sum()),
            "false_acceptance": int((p[~target] != UNRECOGNIZED).sum())}


@torch.no_grad()
def predict_fp32(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device, non_blocking=True)).float().softmax(1).cpu() for x, _ in loader]).numpy()


def main():
    ap = argparse.ArgumentParser(description="FP32 evaluation of released or trained checkpoints.")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--cache", default="cache512")
    ap.add_argument("--class-dirs", nargs=len(CLASSES), default=CLASSES)
    ap.add_argument("--out", default="results/eval.csv")
    ap.add_argument("--save-prob", default=None, help="folder to save the probabilities (.npy) per checkpoint and split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    data = {}
    for split in a.splits:
        paths, labels = list_split(a.data_root, split, a.class_dirs)
        data[split] = (build_cache(paths, a.data_root, a.cache), labels)
    rows = []
    for ck in a.checkpoints:
        model, meta = load_checkpoint(ck, a.device)
        mean, std = normalization(meta["config"])
        row = {"checkpoint": Path(ck).name, "config": meta["config"], "seed": meta.get("seed")}
        for split, (cache, labels) in data.items():
            dl = DataLoader(DocumentImages(cache, labels, IMAGE_SIZE, mean, std, augment=False),
                            batch_size=32, num_workers=4)
            prob = predict_fp32(model, dl, a.device)
            if a.save_prob:
                Path(a.save_prob).mkdir(parents=True, exist_ok=True)
                np.save(Path(a.save_prob) / f"{Path(ck).stem}_{split}.npy", prob)
            row.update({f"{split}_{k}": v for k, v in scores(prob, labels).items()})
        rows.append(row)
        print(row, flush=True)
        del model
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
