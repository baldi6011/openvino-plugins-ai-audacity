// SPDX-License-Identifier: GPL-3.0-only
#include <torch/torch.h>

#include "bsroformer.h"

#include <openvino/openvino.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace ovbsroformer
{
    namespace
    {
        std::string shape_to_string(const ov::Shape& shape)
        {
            std::string str = "[";
            for (size_t i = 0; i < shape.size(); i++)
            {
                if (i) str += ", ";
                str += std::to_string(shape[i]);
            }
            return str + "]";
        }

        // STFT settings of the model (from the model's config).
        constexpr int64_t kNFFT = 2048;
        constexpr int64_t kHop = 441;
        constexpr int64_t kFreqs = kNFFT / 2 + 1;     // 1025
        constexpr int64_t kChannels = 2;
        constexpr int64_t kRows = kFreqs * kChannels; // 2050: frequency and channel are interleaved: row = f * 2 + s

        // Chunking (inference settings of the model's config).
        constexpr int64_t kNumOverlap = 2;
    }

    struct BSRoformer_impl
    {
        BSRoformer_impl(const char* model_path, const std::string& device, const std::string& cache_dir)
        {
            ov::Core core;

            if (!cache_dir.empty())
            {
                core.set_property(ov::cache_dir(cache_dir));
            }

            _compiled = core.compile_model(model_path, device);

            // expecting a static [1, 2050, frames, 2] input and an output of the same shape.
            const auto in_shape = _compiled.input(0).get_shape();
            if (in_shape.size() != 4 || in_shape[0] != 1 || in_shape[1] != (size_t)kRows || in_shape[3] != 2)
            {
                throw std::runtime_error(std::string("Unexpected input shape for the BS-RoFormer model: ") +
                    shape_to_string(in_shape) + ". Expected [1, 2050, frames, 2]. Was it exported with export_bs_roformer.py?");
            }

            const auto out_shape = _compiled.output(0).get_shape();
            if (out_shape != in_shape)
            {
                throw std::runtime_error(std::string("Unexpected output shape for the BS-RoFormer model: ") +
                    shape_to_string(out_shape));
            }

            _frames = (int64_t)in_shape[2];
            _chunk = (_frames - 1) * kHop;       // 801 frames <-> 352800 samples (8 seconds)
            _step = _chunk / kNumOverlap;
            _border = _chunk - _step;
            _fade = _chunk / 10;

            _infer_request = _compiled.create_infer_request();

            _window = torch::hann_window(kNFFT);

            // linear fade in at the start and fade out at the end of every chunk.
            _chunk_window = torch::ones({ _chunk });
            _chunk_window.slice(0, 0, _fade).copy_(torch::linspace(0, 1, _fade));
            _chunk_window.slice(0, _chunk - _fade, _chunk).copy_(torch::linspace(1, 0, _fade));
        }

        // chunk: [2, _chunk] -> separated vocals [2, _chunk]
        torch::Tensor separate_chunk(const torch::Tensor& chunk)
        {
            // (2, 1025, frames) complex
            torch::Tensor spec = torch::stft(chunk, kNFFT, kHop, kNFFT, _window,
                true,       //center
                "reflect",  //pad_mode
                false,      //normalized
                true,       //onesided
                true);      //return_complex

            // (s f t) -> ((f s) t), still complex
            torch::Tensor spec_fs = spec.permute({ 1, 0, 2 }).reshape({ kRows, _frames });

            // network input: (2050, frames, 2) real / imag
            torch::Tensor spec_real = torch::view_as_real(spec_fs).contiguous();

            ov::Tensor in_tensor = _infer_request.get_input_tensor();
            std::memcpy(in_tensor.data<float>(), spec_real.data_ptr<float>(), spec_real.numel() * sizeof(float));

            _infer_request.infer();

            ov::Tensor out_tensor = _infer_request.get_output_tensor();
            torch::Tensor mask_real = torch::from_blob(out_tensor.data<float>(), { kRows, _frames, 2 }).clone();

            // apply the complex mask
            torch::Tensor masked = spec_fs * torch::view_as_complex(mask_real);

            // ((f s) t) -> (s f t)
            masked = masked.reshape({ kFreqs, kChannels, _frames }).permute({ 1, 0, 2 }).contiguous();

            // the reference implementation zeroes the DC bin.
            masked.select(1, 0).zero_();

            return torch::istft(masked, kNFFT, kHop, kNFFT, _window,
                true,     //center
                false,    //normalized
                true,     //onesided
                _chunk);  //length
        }

        bool apply(const float* pIn, int64_t nsamples, float*& pVocals, ProgressUpdate fn, void* user)
        {
            if (nsamples <= 0)
            {
                throw std::runtime_error("BSRoformer::Apply called with no samples");
            }

            torch::NoGradGuard no_grad;
            namespace F = torch::nn::functional;

            torch::Tensor mix = torch::from_blob(const_cast<float*>(pIn), { kChannels, nsamples }).clone();

            // (same steps as demix() in the reference implementation)
            const bool padded = nsamples > 2 * _border;
            if (padded)
            {
                mix = F::pad(mix, F::PadFuncOptions({ _border, _border }).mode(torch::kReflect));
            }

            const int64_t length = mix.size(1);
            torch::Tensor result = torch::zeros({ kChannels, length });
            torch::Tensor counter = torch::zeros({ length });

            const int64_t total_chunks = (length + _step - 1) / _step;
            int64_t chunk_index = 0;

            for (int64_t i = 0; i < length; i += _step, chunk_index++)
            {
                const int64_t chunk_len = std::min(_chunk, length - i);
                torch::Tensor part = mix.slice(1, i, i + chunk_len);

                if (chunk_len < _chunk)
                {
                    const int64_t pad_amount = _chunk - chunk_len;
                    if (chunk_len > _chunk / 2)
                    {
                        part = F::pad(part, F::PadFuncOptions({ 0, pad_amount }).mode(torch::kReflect));
                    }
                    else
                    {
                        part = F::pad(part, F::PadFuncOptions({ 0, pad_amount }));
                    }
                }

                torch::Tensor out = separate_chunk(part.contiguous());

                const bool first = (i == 0);
                const bool last = (i + _step >= length);

                torch::Tensor window = _chunk_window;
                if (first || last)
                {
                    window = _chunk_window.clone();
                    if (first) window.slice(0, 0, _fade).fill_(1);
                    if (last) window.slice(0, _chunk - _fade, _chunk).fill_(1);
                }

                result.slice(1, i, i + chunk_len) += out.slice(1, 0, chunk_len) * window.slice(0, 0, chunk_len);
                counter.slice(0, i, i + chunk_len) += window.slice(0, 0, chunk_len);

                if (fn)
                {
                    const double perc = 100.0 * (double)(chunk_index + 1) / (double)total_chunks;
                    if (!fn(perc, user))
                    {
                        return false;
                    }
                }
            }

            result = result / counter;
            result = torch::nan_to_num(result, 0.0);

            if (padded)
            {
                result = result.slice(1, _border, length - _border);
            }
            result = result.contiguous();

            _vocals.resize((size_t)(kChannels * nsamples));
            std::memcpy(_vocals.data(), result.data_ptr<float>(), _vocals.size() * sizeof(float));
            pVocals = _vocals.data();

            return true;
        }

        ov::CompiledModel _compiled;
        ov::InferRequest _infer_request;
        torch::Tensor _window;
        torch::Tensor _chunk_window;
        std::vector<float> _vocals;

        int64_t _frames = 0;
        int64_t _chunk = 0;
        int64_t _step = 0;
        int64_t _border = 0;
        int64_t _fade = 0;
    };

    BSRoformer::BSRoformer(const char* model_path, const std::string& device, const std::string& cache_dir)
    {
        _impl = std::make_shared<BSRoformer_impl>(model_path, device, cache_dir);
    }

    bool BSRoformer::Apply(const float* pIn, int64_t nsamples, float*& pVocals, ProgressUpdate fn, void* progress_update_user)
    {
        return _impl->apply(pIn, nsamples, pVocals, fn, progress_update_user);
    }

    int64_t BSRoformer::ChunkSamples() const
    {
        return _impl->_chunk;
    }
}
