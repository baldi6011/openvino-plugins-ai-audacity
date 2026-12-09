# BS-RoFormer vocal separation for the OpenVINO Music Separation effect

The Music Separation effect has a third mode, **"(2 Stem) Instrumental, Vocals - BS-RoFormer"**. It uses
the viperx BS-RoFormer (ep 317) model, which is generally cleaner for vocals than HTDemucs, but much slower
(it is a large transformer; a GPU is strongly recommended).

The model has to be converted to OpenVINO format once. Only the neural network is converted: the STFT, the
mask multiplication, the inverse STFT and the overlapping chunking are done by the plugin
(`mod-openvino/bsroformer.cpp`), following `demix()` of ZFTurbo/Music-Source-Separation-Training.

## Getting the model files

Run the **Export BS-RoFormer model (OpenVINO format)** workflow (Actions tab), download the
`bs-roformer-openvino` artifact, and put `bs_roformer.xml` and `bs_roformer.bin` into a folder named
`bs_roformer` inside either

* `C:\Users\<you>\AppData\Roaming\audacity\openvino-models\` (no admin rights needed), or
* `openvino-models\` next to Audacity.exe.

Or run it yourself:

    pip install torch openvino numpy einops rotary-embedding-torch beartype pyyaml packaging
    git clone https://github.com/ZFTurbo/Music-Source-Separation-Training.git msst
    # weights: https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt
    python export_bs_roformer.py --msst msst --config msst/configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
        --ckpt model_bs_roformer_ep_317_sdr_12.9755.ckpt --out bs_roformer

Converting needs a few GB of RAM. Add `--fp32` to keep fp32 weights (about twice the size).

## Model interface

* input  `stft_repr`: `float32 [1, 2050, 801, 2]` - STFT (n_fft 2048, hop 441, hann window, center) of one
  8 second stereo chunk at 44.1 kHz; real/imag in the last axis; frequency and channel interleaved (row = f * 2 + s).
* output `mask`: `float32 [1, 2050, 801, 2]` - complex mask, same layout.

## Licensing

The model weights are third-party work (viperx / the UVR community). Check their terms before redistributing
the converted files. This repository does not include them.
