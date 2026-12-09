#!/usr/bin/env python3
"""
Export the viperx BS-RoFormer (ep 317, vocals) "core" network to OpenVINO IR for the
OpenVINO AI Plugins for Audacity.

The STFT / iSTFT and the chunking are done by the plugin (C++). This script only exports
the part in between:

    input  "stft_repr" : float32 [1, 2050, 801, 2]
           = STFT of one 8 s stereo chunk (44.1 kHz, n_fft 2048, hop 441, hann window,
             center=True), real/imag in the last axis, frequency and channel interleaved
             as (f s) -> row index = f * 2 + s.
    output "mask"      : float32 [1, 2050, 801, 2]   (complex mask, real/imag in the last axis)

Usage:
    python export_bs_roformer.py --msst Music-Source-Separation-Training \
        --config model_bs_roformer_ep_317_sdr_12.9755.yaml \
        --ckpt   model_bs_roformer_ep_317_sdr_12.9755.ckpt \
        --out    out_dir [--check]
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import yaml


class Core(nn.Module):
    """BSRoformer.forward() without the STFT in front and the mask/iSTFT behind."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, stft_repr):                      # (1, F*S, T, 2)
        m = self.m
        b, fs, t, c = stft_repr.shape
        x = stft_repr.permute(0, 2, 1, 3).reshape(b, t, fs * c)      # b t (f c)
        x = m.band_split(x)                                           # b t bands d
        for blocks in m.layers:
            time_tr, freq_tr = blocks[-2], blocks[-1]                 # (no linear transformer in this model)
            _, _, nb, d = x.shape
            x = x.permute(0, 2, 1, 3).reshape(b * nb, t, d)           # (b f) t d
            x = time_tr(x)
            x = x.reshape(b, nb, t, d).permute(0, 2, 1, 3)            # b t f d
            x = x.reshape(b * t, nb, d)                               # (b t) f d
            x = freq_tr(x)
            x = x.reshape(b, t, nb, d)
        x = m.final_norm(x)
        mask = m.mask_estimators[0](x)                                # b t (f c)
        return mask.reshape(b, t, fs, 2).permute(0, 2, 1, 3)          # b (f s) t c


def load_model(msst_dir, config_path, ckpt_path, depth=0):
    # Import only bs_roformer.py / attend.py (the package __init__ pulls in unrelated models and extra
    # dependencies such as librosa), by registering stub packages that point at the right folders.
    import types
    sys.path.insert(0, msst_dir)
    for name, sub in (("models", "models"), ("models.bs_roformer", os.path.join("models", "bs_roformer"))):
        pkg = types.ModuleType(name)
        pkg.__path__ = [os.path.join(msst_dir, sub)]
        sys.modules[name] = pkg
    from models.bs_roformer.bs_roformer import BSRoformer
    with open(config_path) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    if depth:
        cfg["model"]["depth"] = depth
    model = BSRoformer(**dict(cfg["model"]))
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("loaded checkpoint; missing keys:", len(missing), "unexpected keys:", len(unexpected))
    if missing[:5]:
        print("  missing (first 5):", missing[:5])
    if unexpected[:5]:
        print("  unexpected (first 5):", unexpected[:5])
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)          # inference only: don't let autograd keep activations around
    return model, cfg


# ---- host-side steps (the plugin does the same in C++ with libtorch) ----------------------
N_FFT, HOP = 2048, 441


def host_stft(chunk):                                  # chunk: (2, N) -> (2050, T, 2), complex view kept
    win = torch.hann_window(N_FFT)
    st = torch.stft(chunk, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win,
                    center=True, normalized=False, return_complex=True)   # (2, 1025, T)
    real = torch.view_as_real(st)                                          # (2, 1025, T, 2)
    t = real.shape[2]
    return real.permute(1, 0, 2, 3).reshape(1025 * 2, t, 2).contiguous()    # (f s) t c


def host_apply_mask(stft_real, mask, length):          # both (2050, T, 2) -> (2, length)
    win = torch.hann_window(N_FFT)
    t = stft_real.shape[1]
    out = torch.view_as_complex(stft_real.contiguous()) * torch.view_as_complex(mask.contiguous())  # (2050, T)
    out = out.reshape(1025, 2, t).permute(1, 0, 2).contiguous()            # s f t
    out[:, 0] = 0                                                          # zero_dc
    return torch.istft(out, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win,
                       center=True, normalized=False, length=length, return_complex=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--msst", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="compare against the original model")
    ap.add_argument("--fp32", action="store_true", help="keep weights in fp32 (default: fp16 on disk)")
    ap.add_argument("--chunk", type=int, default=0, help="override chunk size in samples (testing only)")
    ap.add_argument("--depth", type=int, default=0, help="override number of layers (testing only)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model, cfg = load_model(a.msst, a.config, a.ckpt, a.depth)
    chunk = a.chunk if a.chunk else int(cfg["audio"]["chunk_size"])
    T = chunk // HOP + 1
    core = Core(model).eval()
    print(f"chunk={chunk} samples, frames T={T}")

    torch.manual_seed(0)
    # test audio: a few sines + noise, stereo
    tt = torch.arange(chunk) / 44100.0
    audio = torch.stack([
        0.3 * torch.sin(2 * np.pi * 220 * tt) + 0.2 * torch.sin(2 * np.pi * 1330 * tt) + 0.05 * torch.randn(chunk),
        0.3 * torch.sin(2 * np.pi * 330 * tt) + 0.2 * torch.sin(2 * np.pi * 990 * tt) + 0.05 * torch.randn(chunk)])

    x = host_stft(audio)[None]                         # (1, 2050, T, 2)
    assert x.shape == (1, 2050, T, 2), x.shape

    with torch.no_grad():
        if a.check:
            t0 = time.time()
            ref_audio = model(audio[None])[0, 0]       # original forward -> (2, chunk)
            print(f"original forward: {time.time()-t0:.1f}s")
            mask_t = core(x)
            mine = host_apply_mask(x[0], mask_t[0], chunk)
            d = (ref_audio - mine).abs().max().item()
            print(f"[check 1] torch Core + host STFT/iSTFT vs original forward: max abs diff = {d:.3e}")
            assert d < 1e-4, "decomposition does not match the original model!"
        else:
            mask_t = core(x)

    import openvino as ov
    print("openvino", ov.__version__)
    import gc
    gc.collect()
    t0 = time.time()
    with torch.no_grad():
        ov_model = ov.convert_model(core, example_input=x)
    print(f"converted in {time.time()-t0:.1f}s")
    del core
    gc.collect()
    ov_model.reshape([1, 2050, T, 2])                  # static shapes (the plugin feeds fixed-size chunks)
    ov_model.inputs[0].get_tensor().set_names({"stft_repr"})
    ov_model.outputs[0].get_tensor().set_names({"mask"})
    xml = os.path.join(a.out, "bs_roformer.xml")
    ov.save_model(ov_model, xml, compress_to_fp16=not a.fp32)
    print("saved", xml, os.path.getsize(xml.replace(".xml", ".bin")) / 1e6, "MB bin")

    if a.check:
        core_ov = ov.Core()
        m2 = core_ov.read_model(xml)
        print("reloaded IR; inputs:", [(i.get_any_name(), str(i.partial_shape)) for i in m2.inputs],
              "outputs:", [(o.get_any_name(), str(o.partial_shape)) for o in m2.outputs])
        comp = core_ov.compile_model(m2, "CPU")
        t0 = time.time()
        res = comp([x.numpy()])[0]
        print(f"OpenVINO CPU inference: {time.time()-t0:.1f}s")
        mask_ov = torch.from_numpy(res)
        dm = (mask_ov - mask_t).abs().max().item()
        rel = ((mask_ov - mask_t).norm() / mask_t.norm()).item()
        print(f"[check 2] OpenVINO mask vs torch mask: max abs diff = {dm:.3e}, relative L2 = {rel:.3e}")
        with torch.no_grad():
            out_ov = host_apply_mask(x[0], mask_ov[0], chunk)
        err = (out_ov - ref_audio).pow(2).sum()
        sig = ref_audio.pow(2).sum()
        snr = 10 * torch.log10(sig / err.clamp_min(1e-20)).item()
        print(f"[check 3] separated audio via OpenVINO vs original: SNR = {snr:.1f} dB")
    if a.check:
        ck = os.path.join(a.out, "_check")
        os.makedirs(ck, exist_ok=True)
        np.save(os.path.join(ck, "x.npy"), x.numpy())
        np.save(os.path.join(ck, "mask_torch.npy"), mask_t.numpy())
    print("done")


if __name__ == "__main__":
    main()
