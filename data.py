import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
STORED_SIDE = 512
IMAGE_FILES = (".jpg", ".tif")


def to_stored_jpeg(path, grayscale=False):
    import cv2
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        a = np.asarray(img.convert("L" if grayscale else "RGB"))
    h, w = a.shape[:2]
    s = STORED_SIDE / max(h, w)
    a = cv2.resize(a, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def to_input(img, res, mean, std):
    img = img.resize((res, res), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
    return (x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1)


def class_names(data_root, class_dirs=None, default=None):
    if class_dirs:
        return list(class_dirs)
    f = Path(data_root) / "classes.txt"
    if f.exists():
        return [c.strip() for c in f.read_text().splitlines() if c.strip()]
    return list(default)


def list_split(data_root, split, class_dirs):
    paths, labels = [], []
    for y, c in enumerate(class_dirs):
        d = Path(data_root) / split / c
        if not d.is_dir():
            raise FileNotFoundError(f"missing class folder: {d}")
        files = sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_FILES)
        paths += files
        labels += [y] * len(files)
    return paths, np.asarray(labels, dtype=np.int64)


def build_cache(paths, data_root, cache_root, grayscale=False, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    data_root, cache_root = Path(data_root), Path(cache_root) / ("gray" if grayscale else "rgb")
    out = [(cache_root / Path(p).relative_to(data_root)).with_suffix(".jpg") for p in paths]

    def one(pair):
        src, dst = pair
        if dst.exists() and dst.stat().st_mtime >= Path(src).stat().st_mtime:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(to_stored_jpeg(src, grayscale))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, zip(paths, out)))
    return out


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2**32)


class DocumentImages(Dataset):

    def __init__(self, cache_paths, labels, res, mean, std, augment):
        self.paths, self.labels = [str(p) for p in cache_paths], np.asarray(labels, dtype=np.int64)
        self.res, self.augment = res, augment
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2
        img = np.asarray(Image.open(self.paths[i]).convert("RGB"))
        if self.augment:
            h, w = img.shape[:2]
            s = np.random.uniform(0.95, 1.05)
            tx, ty = np.random.uniform(-0.03, 0.03) * w, np.random.uniform(-0.03, 0.03) * h
            M = np.float32([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]])
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = Image.fromarray(img).resize((self.res, self.res), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        return (x - self.mean) / self.std, self.labels[i]
