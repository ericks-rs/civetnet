import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

CLASSES = ["letter", "form", "email", "handwritten", "advertisement", "scientific_report", "scientific_publication",
           "specification", "file_folder", "news_article", "budget", "invoice", "presentation", "questionnaire",
           "resume", "memo"]
SPLITS = {"train": 750, "val": 200, "test": 310}
MARGIN = {"train": 40, "val": 500, "test": 500}
SEED = 42
HAMMING = 10
COLUMNS = ["id", "sumber_path", "kelas", "y", "split", "urutan_acak"]
ARCHIVE_SHA256 = "3577e655813922098cd776422479017be37612ec17a65076b1b62199bf8b28a2"
SOURCE = "https://adamharley.com/rvl-cdip/"


def image_id(rel):
    return rel.rsplit(".", 1)[0].replace("/", "_")


def read_labels(labels_dir, split):
    rows = []
    with open(Path(labels_dir) / f"{split}.txt") as f:
        for line in f:
            if line.strip():
                p, y = line.split()
                rows.append((p, int(y)))
    assert len({p for p, _ in rows}) == len(rows)
    return rows


def candidates(labels_dir):
    out = {}
    for split, n in SPLITS.items():
        lab = read_labels(labels_dir, split)
        for y in range(len(CLASSES)):
            cand = np.array(sorted(p for p, c in lab if c == y))
            perm = np.random.RandomState(SEED).permutation(len(cand))
            out[split, y] = [str(cand[j]) for j in perm[:n + MARGIN[split]]]
    return out


class HashingReader:

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        return b


def extract(archive, wanted, dst):
    pattern = re.compile(r"(images[a-z]/.+)$")
    found = 0
    with open(archive, "rb") as raw:
        reader = HashingReader(raw)
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:
            for m in tar:
                g = pattern.search(m.name) if m.isfile() else None
                if g and g.group(1) in wanted:
                    p = dst / g.group(1)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(tar.extractfile(m).read())
                    found += 1
        while reader.read(1 << 24):
            pass
    missing = [p for p in wanted if not (dst / p).exists()]
    assert not missing, f"{len(missing)} files not found in the archive, e.g. {missing[:3]}"
    return reader.h.hexdigest()


def readable(path):
    with Image.open(path) as img:
        img.load()
        a = np.asarray(ImageOps.exif_transpose(img).convert("L"))
    assert a.ndim == 2 and a.size > 0


def fingerprint(path):
    b = path.read_bytes()
    with Image.open(path) as im:
        g = ImageOps.exif_transpose(im).convert("L").resize((17, 16), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return hashlib.md5(b).hexdigest(), np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def select(cand, staging):
    rows, md5s, hashes = [], {}, {}
    skipped = {"unreadable": 0, "val": 0, "test": 0}
    order = list(SPLITS)
    for split in order:
        before = order[:order.index(split)]
        prev_h = np.concatenate([np.stack(hashes[s]) for s in before]) if before else None
        prev_md5 = set().union(*(md5s[s] for s in before)) if before else set()
        for y in range(len(CLASSES)):
            taken = 0
            for rank, rel in enumerate(cand[split, y]):
                if taken == SPLITS[split]:
                    break
                p = staging / rel
                try:
                    readable(p)
                except Exception:
                    skipped["unreadable"] += 1
                    continue
                md5, dh = fingerprint(p)
                if prev_h is not None:
                    dist = int(np.unpackbits(np.bitwise_xor(prev_h, dh), axis=1).sum(1).min())
                    if md5 in prev_md5 or dist <= HAMMING:
                        skipped[split] += 1
                        continue
                md5s.setdefault(split, set()).add(md5)
                hashes.setdefault(split, []).append(dh)
                rows.append({"id": image_id(rel), "sumber_path": rel, "kelas": CLASSES[y], "y": y, "split": split,
                             "urutan_acak": rank})
                taken += 1
            assert taken == SPLITS[split], (split, CLASSES[y], taken)
    return rows, md5s, hashes, skipped


def write_manifest(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_manifest(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["y"], r["urutan_acak"] = int(r["y"]), int(r["urutan_acak"])
    return rows


def check(rows):
    for split, n in SPLITS.items():
        for y, c in enumerate(CLASSES):
            k = sum(r["split"] == split and r["y"] == y and r["kelas"] == c for r in rows)
            assert k == n, (split, c, k)
    ids = {s: {r["id"] for r in rows if r["split"] == s} for s in SPLITS}
    assert len({r["id"] for r in rows}) == len(rows)
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"])


def cross_split(md5s, hashes):
    order = list(SPLITS)
    same_md5 = sum(len(md5s[a] & md5s[b]) for i, a in enumerate(order) for b in order[i + 1:])
    nearest = 256
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            hb = np.stack(hashes[b])
            for h in hashes[a]:
                nearest = min(nearest, int(np.unpackbits(np.bitwise_xor(hb, h), axis=1).sum(1).min()))
    return same_md5, nearest


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Build the balanced subset of RVL-CDIP from the official archive.")
    ap.add_argument("--archive", required=True, help="rvl-cdip.tar.gz")
    ap.add_argument("--labels", required=True, help="folder with the official train.txt, val.txt and test.txt")
    ap.add_argument("--out", required=True, help="output folder: <out>/{train,val,test}/<class>/<id>.tif")
    ap.add_argument("--manifest", default=None, help="use this manifest instead of sampling again")
    a = ap.parse_args()

    out = Path(a.out)
    staging = out / "_archive"
    if a.manifest:
        rows = read_manifest(a.manifest)
        official = {s: dict(read_labels(a.labels, s)) for s in SPLITS}
        assert all(official[r["split"]][r["sumber_path"]] == r["y"] for r in rows), "labels differ from the official files"
        cand = None
        wanted = {r["sumber_path"] for r in rows}
    else:
        cand = candidates(a.labels)
        wanted = {p for v in cand.values() for p in v}
    print(f"reading {a.archive} ({len(wanted)} files to extract)", flush=True)
    sha = extract(a.archive, wanted, staging)
    print(f"archive sha256 {sha} ({'matches' if sha == ARCHIVE_SHA256 else 'DIFFERS FROM'} the expected value)",
          flush=True)

    if cand is not None:
        rows, md5s, hashes, skipped = select(cand, staging)
    else:
        md5s, hashes = {}, {}
        for r in rows:
            m, h = fingerprint(staging / r["sumber_path"])
            md5s.setdefault(r["split"], set()).add(m)
            hashes.setdefault(r["split"], []).append(h)
        skipped = None
    check(rows)
    same_md5, nearest = cross_split(md5s, hashes)

    for r in rows:
        dst = out / r["split"] / r["kelas"] / f"{r['id']}.tif"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging / r["sumber_path"]), dst)
    shutil.rmtree(staging)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    if cand is not None:
        manifest = out / "manifest_rvl_cdip_balanced.csv"
        write_manifest(rows, manifest)
        info = {"dataset": "balanced subset of RVL-CDIP", "source": SOURCE, "archive": "rvl-cdip.tar.gz",
                "archive_sha256": ARCHIVE_SHA256, "sampling_seed": SEED,
                "rule": "for each official split and class: candidate paths sorted, permuted with "
                        "numpy.random.RandomState(42).permutation, taken in that order without replacement until "
                        "750 (train), 200 (val) or 310 (test) images; splits processed in the order train, val, test; "
                        "a val candidate is skipped if its file MD5 equals, or its 256-bit dHash is within Hamming "
                        "distance 10 of, a selected train image; a test candidate is skipped under the same rule "
                        "against the selected train and val images",
                "dhash": "grayscale, EXIF orientation applied, resized to 17 x 16 (bilinear), sign of horizontal "
                         "differences, 256 bits",
                "images_per_class": SPLITS, "total": {s: n * len(CLASSES) for s, n in SPLITS.items()},
                "classes": CLASSES, "skipped_near_duplicate": {"val": skipped["val"], "test": skipped["test"]},
                "skipped_unreadable": skipped["unreadable"],
                "cross_split_identical_md5": same_md5, "cross_split_min_dhash_distance": nearest,
                "manifest": "manifest_rvl_cdip_balanced.csv", "manifest_sha256": sha256_file(manifest),
                "manifest_columns": {"id": "official relative path without extension, '/' replaced by '_'",
                                     "sumber_path": "official relative path in the archive and label files",
                                     "kelas": "class name", "y": "official class index (0-15)",
                                     "split": "official split", "urutan_acak": "position in the seeded permutation"}}
        (out / "info_sampling.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"manifest {manifest} sha256 {info['manifest_sha256']}", flush=True)
        print(f"skipped near-duplicates: val {skipped['val']}, test {skipped['test']}; unreadable "
              f"{skipped['unreadable']}", flush=True)
    print(f"images: " + ", ".join(f"{s} {sum(r['split'] == s for r in rows)}" for s in SPLITS)
          + f" | cross-split identical MD5 {same_md5} | nearest cross-split dHash distance {nearest}", flush=True)


if __name__ == "__main__":
    main()
