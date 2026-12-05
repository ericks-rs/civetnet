import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

from civetnet import CLASSES, IMAGE_SIZE, normalization
from data import to_input, to_stored_jpeg

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Classifier:
    def __init__(self, weights, device="cpu", config="Civet-S16-4", grayscale=False):
        self.grayscale = grayscale
        self.onnx = str(weights).lower().endswith(".onnx")
        if self.onnx:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
            self.input = self.sess.get_inputs()[0].name
            self.classes, self.config = CLASSES, config
        else:
            import torch
            from civetnet import load_checkpoint
            self.torch, self.device = torch, device
            self.model, meta = load_checkpoint(weights, device)
            self.classes, self.config = meta["classes"], meta["config"]
            self.grayscale = grayscale or meta.get("grayscale", False)
        self.mean, self.std = normalization(self.config)

    def prepare(self, path):
        img = Image.open(io.BytesIO(to_stored_jpeg(path, self.grayscale))).convert("RGB")
        return to_input(img, IMAGE_SIZE, self.mean, self.std).numpy()

    def __call__(self, path):
        x = self.prepare(path)[None]
        if self.onnx:
            logits = self.sess.run(None, {self.input: x})[0]
        else:
            with self.torch.no_grad():
                logits = self.model(self.torch.from_numpy(x).to(self.device)).float().cpu().numpy()
        return softmax(logits)[0]


def main():
    ap = argparse.ArgumentParser(description="Classify document images with CivetNet.")
    ap.add_argument("--weights", required=True, help=".pt checkpoint or .onnx file")
    ap.add_argument("--config", default="Civet-S16-4", help="configuration of an .onnx file (sets the normalization)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--grayscale", action="store_true", help="preprocess as 8-bit grayscale, as for the RVL-CDIP models")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    a = ap.parse_args()
    files = []
    for p in map(Path, a.inputs):
        files += sorted(f for f in p.rglob("*") if f.suffix.lower() in EXT) if p.is_dir() else [p]
    clf = Classifier(a.weights, a.device, a.config, a.grayscale)
    for f in files:
        prob = clf(f)
        k = int(prob.argmax())
        print(f"{f}\t{clf.classes[k]}\t{prob[k]:.4f}")


if __name__ == "__main__":
    main()
