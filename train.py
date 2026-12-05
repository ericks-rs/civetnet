import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from civetnet import CLASSES, CONFIGS, IMAGE_SIZE, build_model, normalization
from data import DocumentImages, build_cache, class_names, list_split, seed_worker

EPOCHS = 15
RECIPES = {
    "civet": {"optimizer": "adamw", "lr": 1e-3, "lr_new": 3e-3, "lr_blocks": 3e-5, "weight_decay": 0.01,
              "label_smoothing": 0.1, "micro_batch": 16, "batch": 64, "freeze_epochs": 2},
    "efficientnetv2": {"optimizer": "rmsprop_tf", "lr": 1e-3, "weight_decay": 0.0, "label_smoothing": 0.1,
                       "micro_batch": 16, "batch": 64},
    "vit": {"optimizer": "sgd", "lr": 0.03, "weight_decay": 0.0, "label_smoothing": 0.0, "micro_batch": 16, "batch": 512},
    "cvt": {"optimizer": "sgd", "lr": 0.01, "weight_decay": 0.0, "label_smoothing": 0.0, "micro_batch": 8, "batch": 512},
}


def make_optimizer(model, head, r):
    if r["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=r["lr"], momentum=0.9, weight_decay=0.0)
    if r["optimizer"] == "rmsprop_tf":
        from timm.optim import RMSpropTF
        return RMSpropTF(model.parameters(), lr=r["lr"], alpha=0.9, momentum=0.9, eps=1e-3, weight_decay=0.0)
    id_head = {id(p) for p in head.parameters()}
    id_blocks = {id(p) for p in head.blocks.parameters()}
    return torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in id_head], "lr": r["lr"]},
        {"params": [p for p in head.parameters() if id(p) not in id_blocks], "lr": r["lr_new"]},
        {"params": list(head.blocks.parameters()), "lr": r["lr_blocks"]}], weight_decay=r["weight_decay"])


@torch.no_grad()
def predict(model, loader, amp=True):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(model(x.cuda(non_blocking=True)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def train_one(config, seed, train_set, val_set, out_dir, classes=CLASSES, grayscale=False, workers=4):
    family = CONFIGS[config][0]
    r = RECIPES[family]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, head = build_model(config, len(classes), pretrained=True)
    model = model.cuda()
    opt = make_optimizer(model, head, r)
    scaler = torch.amp.GradScaler("cuda")
    accum = r["batch"] // r["micro_batch"]
    dl = DataLoader(train_set, batch_size=r["micro_batch"], shuffle=True, drop_last=True, num_workers=workers,
                    pin_memory=True, persistent_workers=True, worker_init_fn=seed_worker,
                    generator=torch.Generator().manual_seed(seed))
    dl_val = DataLoader(val_set, batch_size=min(64, 2 * r["micro_batch"]), shuffle=False, num_workers=2, pin_memory=True)
    steps_per_epoch = len(dl) // accum
    n_steps, warm = EPOCHS * steps_per_epoch, max(1, steps_per_epoch)
    base = [g["lr"] for g in opt.param_groups]
    loss_fn = nn.CrossEntropyLoss(label_smoothing=r["label_smoothing"])

    freeze_steps = r.get("freeze_epochs", 0) * steps_per_epoch
    frozen_groups = (0, 2) if freeze_steps else ()
    frozen = [p for j in frozen_groups for p in opt.param_groups[j]["params"]]
    for p in frozen:
        p.requires_grad_(False)

    log, step, epoch, t0 = [], 0, 0, time.time()
    while step < n_steps:
        model.train()
        epoch += 1
        for i, (x, y) in enumerate(dl):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x).float(), y) / accum
            scaler.scale(loss).backward()
            if (i + 1) % accum:
                continue
            f = (step + 1) / warm if step < warm else \
                0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, n_steps - warm)))
            for j, (g, b) in enumerate(zip(opt.param_groups, base)):
                fj = f
                if j in frozen_groups:
                    fj = 0.0 if step < freeze_steps else f * min(1.0, (step - freeze_steps + 1) / warm)
                g["lr"] = b * fj
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if freeze_steps and step == freeze_steps:
                for p in frozen:
                    p.requires_grad_(True)
            if step >= n_steps:
                break
        prob = predict(model, dl_val)
        row = {"epoch": epoch, "step": step, "last_loss": loss.item() * accum,
               "val_accuracy": float((prob.argmax(1) == val_set.labels).mean()), "seconds": round(time.time() - t0, 1)}
        log.append(row)
        print(f"  {config} seed {seed} epoch {epoch:2d} loss {row['last_loss']:.3f} val {row['val_accuracy']:.4f}",
              flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": config, "classes": list(classes), "image_size": IMAGE_SIZE, "grayscale": grayscale,
                "seed": seed, "epoch": epoch, "state_dict": state}, out_dir / "checkpoint.pt")
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune one configuration of the paper.")
    ap.add_argument("--data-root", required=True, help="folder with train/ and val/ subfolders")
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--cache", default="cache512", help="folder for the stored 512 px JPEG images")
    ap.add_argument("--class-dirs", nargs="+", default=None,
                    help="class folder names in class order (default: <data-root>/classes.txt, else civetnet.CLASSES)")
    ap.add_argument("--grayscale", action="store_true", help="store the 512 px JPEG images as 8-bit grayscale")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    classes = class_names(a.data_root, a.class_dirs, CLASSES)
    print(f"{len(classes)} classes: {', '.join(classes)}", flush=True)
    mean, std = normalization(a.config)
    sets = {}
    for split, augment in (("train", True), ("val", False)):
        paths, labels = list_split(a.data_root, split, classes)
        cache = build_cache(paths, a.data_root, a.cache, a.grayscale)
        sets[split] = DocumentImages(cache, labels, IMAGE_SIZE, mean, std, augment)
        print(f"{split}: {len(paths)} images", flush=True)
    for seed in a.seeds:
        out_dir = Path(a.out) / a.config.replace("/", "") / f"seed{seed}"
        if (out_dir / "checkpoint.pt").exists():
            print(f"skip {out_dir} (checkpoint exists)")
            continue
        train_one(a.config, seed, sets["train"], sets["val"], out_dir, classes, a.grayscale, a.workers)


if __name__ == "__main__":
    main()
