#!/usr/bin/env python3
"""Runs the ORIGINAL PyTorch model on a synthetic test chunk and stores input/output for verify_ir.py.

usage: make_ref.py <msst_dir> <config.yaml> <ckpt> <out_dir> <chunk_samples> <depth (0 = as in config)>
"""
import os, sys
import numpy as np
import torch
import export_bs_roformer as E

msst, cfgp, ckpt, out, chunk, depth = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
model, cfg = E.load_model(msst, cfgp, ckpt, depth)
core = E.Core(model).eval()
torch.manual_seed(0)
tt = torch.arange(chunk) / 44100.0
audio = torch.stack([
    0.3 * torch.sin(2 * np.pi * 220 * tt) + 0.2 * torch.sin(2 * np.pi * 1330 * tt) + 0.05 * torch.randn(chunk),
    0.3 * torch.sin(2 * np.pi * 330 * tt) + 0.2 * torch.sin(2 * np.pi * 990 * tt) + 0.05 * torch.randn(chunk)])
x = E.host_stft(audio)[None]
with torch.no_grad():
    mask = core(x)
    ref = E.host_apply_mask(x[0], mask[0], chunk)
    full = model(audio[None])[0, 0]                      # the original forward(), for the check below
d = (full - ref).abs().max().item()
print(f"decomposition vs original forward(): max abs diff {d:.3e}")
assert d < 1e-4, "export wrapper does not reproduce the original model"
os.makedirs(out, exist_ok=True)
np.save(f"{out}/x.npy", x.numpy())
np.save(f"{out}/mask_torch.npy", mask.numpy())
print("saved reference", tuple(x.shape), tuple(mask.shape))
