#!/usr/bin/env python3
"""Loads the exported IR with whatever OpenVINO is installed and compares it with the PyTorch reference.

usage: verify_ir.py <bs_roformer.xml> <ref_dir> [device]
Exit code is non-zero if the result doesn't match.
"""
import sys, time
import numpy as np
import openvino as ov

xml, refdir = sys.argv[1], sys.argv[2]
device = sys.argv[3] if len(sys.argv) > 3 else "CPU"
print("openvino", ov.__version__)
core = ov.Core()
m = core.read_model(xml)
print("inputs :", [(i.get_any_name(), str(i.partial_shape), i.element_type.get_type_name()) for i in m.inputs])
print("outputs:", [(o.get_any_name(), str(o.partial_shape)) for o in m.outputs])
comp = core.compile_model(m, device)
x = np.load(f"{refdir}/x.npy")
ref = np.load(f"{refdir}/mask_torch.npy")
t0 = time.time()
res = comp([x])[0]
print(f"inference on {device}: {time.time() - t0:.2f}s, output {res.shape}")
rel = np.linalg.norm(res - ref) / np.linalg.norm(ref)
d = np.abs(res - ref)
print(f"mask vs PyTorch: max abs diff {d.max():.3e}, mean abs diff {d.mean():.3e}, relative L2 error {rel:.3e}")
if not np.isfinite(rel) or rel > 0.05:
    print("FAILED: the exported model does not match the PyTorch model")
    sys.exit(1)
print("OK")
