import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch

from civetnet import CLASSES, CONFIGS, IMAGE_SIZE, build_model

WARMUP, RUNS = 10, 60


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_gflops(config, num_classes=len(CLASSES)):
    import timm
    from torch.utils.flop_counter import FlopCounterMode
    timm.layers.set_fused_attn(False)
    m, _ = build_model(config, num_classes)
    m.train()
    for mod in m.modules():
        if isinstance(mod, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm)) or "DropPath" in type(mod).__name__:
            mod.eval()
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    timm.layers.set_fused_attn(True)
    return fc.get_total_flops() / 1e9


def latency(onnx_path, threads, seed=0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(seed)).numpy()
    for _ in range(WARMUP):
        sess.run(None, {name: x})
    t = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def main():
    ap = argparse.ArgumentParser(description="Parameters, GFLOPs, ONNX size and CPU latency.")
    ap.add_argument("--configs", nargs="*", default=[], help="configuration names, or 'all'")
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--out", default="results/benchmark.csv")
    a = ap.parse_args()
    configs = list(CONFIGS) if a.configs == ["all"] else a.configs
    rows = []
    for c in configs:
        m, _ = build_model(c, len(CLASSES))
        rows.append({"config": c, "params_m": round(count_params(m) / 1e6, 2), "gflops": round(count_gflops(c), 2)})
        print(rows[-1], flush=True)
    for ck in a.checkpoints:
        from export_onnx import export
        onnx_path, diff, same, size_mb = export(ck)
        meta = torch.load(ck, map_location="cpu", weights_only=True)
        c = meta["config"]
        n = len(meta["classes"])
        m, _ = build_model(c, n)
        row = {"config": c, "params_m": round(count_params(m) / 1e6, 2), "gflops": round(count_gflops(c, n), 2),
               "onnx_mb": round(size_mb, 1), "max_abs_diff": diff, "same_argmax": same}
        for th in (1, 4):
            med, p95 = latency(onnx_path, th)
            row[f"median_{th}t_ms"], row[f"p95_{th}t_ms"] = round(med, 1), round(p95, 1)
        row["cpu"] = platform.processor()
        rows.append(row)
        print(row, flush=True)
    if rows:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
