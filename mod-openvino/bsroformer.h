// SPDX-License-Identifier: GPL-3.0-only
//
// BS-RoFormer (viperx, ep 317) vocal separation running on OpenVINO.
//
// Only the neural network itself runs in OpenVINO (see tools/bs_roformer/export_bs_roformer.py).
// The STFT, the mask multiplication, the inverse STFT and the overlapped chunking are done here
// (with libtorch), mirroring the reference implementation in ZFTurbo/Music-Source-Separation-Training.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ovbsroformer
{
    struct BSRoformer_impl;

    // Return false to cancel.
    typedef bool (*ProgressUpdate)(double perc_complete, void* user);

    class BSRoformer
    {
    public:
        // model_path: path to bs_roformer.xml (the .bin must sit next to it).
        // Throws std::runtime_error if the model can't be loaded or isn't the expected one.
        BSRoformer(const char* model_path, const std::string& device = "CPU", const std::string& cache_dir = "");

        // pIn:     planar stereo at 44.1 kHz: nsamples left samples, followed by nsamples right samples.
        // pVocals: on success points at the separated vocals, in the same planar layout.
        //          Owned by this object; valid until the next Apply() or until it is destroyed.
        // Returns true if completed, false if cancelled. Throws std::runtime_error upon error.
        bool Apply(const float* pIn, int64_t nsamples, float*& pVocals,
            ProgressUpdate fn = nullptr, void* progress_update_user = nullptr);

        // Length (in samples at 44.1 kHz) of the chunks that the model works on.
        int64_t ChunkSamples() const;

    private:
        std::shared_ptr<BSRoformer_impl> _impl;
    };
}
