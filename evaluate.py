import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from civetnet import IMAGE_SIZE, load_checkpoint, normalization
from data import DocumentImages, build_cache, class_names, list_split

def scores(prob, y, classes):
    p = prob.argmax(1)
    out = {"accuracy": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
           "errors": int((p != y).sum())}
    if "Unrecognized" in classes:
        u = classes.index("Unrecognized")
        target = y != u
        out.update({"false_rejection": int((p[target] == u).sum()),
                    "misassignment": int(((p[target] != y[target]) & (p[target] != u)).sum()),
                    "false_acceptance": int((p[~target] != u).sum())})
    return out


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
    ap.add_argument("--class-dirs", nargs="+", default=None,
                    help="class folder names in class order (default: <data-root>/classes.txt, else the checkpoint classes)")
    ap.add_argument("--grayscale", action="store_true",
                    help="store the 512 px JPEG images as 8-bit grayscale (default: as recorded in the checkpoint)")
    ap.add_argument("--out", default="results/eval.csv")
    ap.add_argument("--save-prob", default=None, help="folder to save the probabilities (.npy) per checkpoint and split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    first = load_checkpoint(a.checkpoints[0])[1]
    classes, grayscale = first["classes"], a.grayscale or first.get("grayscale", False)
    dirs = class_names(a.data_root, a.class_dirs, classes)
    if len(dirs) != len(classes):
        raise ValueError(f"{len(dirs)} class folders but {len(classes)} classes in the checkpoint")
    data = {}
    for split in a.splits:
        paths, labels = list_split(a.data_root, split, dirs)
        data[split] = (build_cache(paths, a.data_root, a.cache, grayscale), labels)
    rows = []
    for ck in a.checkpoints:
        model, meta = load_checkpoint(ck, a.device)
        if meta["classes"] != classes:
            raise ValueError(f"{ck} has other classes than {a.checkpoints[0]}")
        mean, std = normalization(meta["config"])
        row = {"checkpoint": Path(ck).name, "config": meta["config"], "seed": meta.get("seed")}
        for split, (cache, labels) in data.items():
            dl = DataLoader(DocumentImages(cache, labels, IMAGE_SIZE, mean, std, augment=False),
                            batch_size=32, num_workers=4)
            prob = predict_fp32(model, dl, a.device)
            if a.save_prob:
                Path(a.save_prob).mkdir(parents=True, exist_ok=True)
                np.save(Path(a.save_prob) / f"{Path(ck).stem}_{split}.npy", prob)
            row.update({f"{split}_{k}": v for k, v in scores(prob, labels, classes).items()})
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
