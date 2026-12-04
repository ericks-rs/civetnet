import argparse
from pathlib import Path

import numpy as np
import torch

from civetnet import IMAGE_SIZE, load_checkpoint


def export(ckpt, out=None, seed=0):
    import onnxruntime as ort
    import timm
    timm.layers.set_fused_attn(True)
    model, meta = load_checkpoint(ckpt, "cpu")
    out = Path(out or Path(ckpt).with_suffix(".onnx"))
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        ref = model(x).numpy()
    torch.onnx.export(model, x, str(out), input_names=["image"], output_names=["logits"],
                      dynamo=False, opset_version=17, do_constant_folding=True)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    same = bool(got.argmax() == ref.argmax())
    size_mb = sum(f.stat().st_size for f in out.parent.glob(out.name + "*")) / 1e6
    print(f"{out.name}: {meta['config']} | {size_mb:.1f} MB | max |onnx - torch| = {diff:.2e} | same argmax {same}")
    return out, diff, same, size_mb


def main():
    ap = argparse.ArgumentParser(description="Export a checkpoint to FP32 ONNX.")
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    export(a.checkpoint, a.out)


if __name__ == "__main__":
    main()
