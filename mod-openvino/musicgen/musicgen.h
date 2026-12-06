// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <optional>
#include <vector>
#include <string>
#include <memory>
#include "musicgen_config.h"

namespace ov_musicgen
{
   class MusicGen
   {
   public:

      MusicGen(MusicGenConfig& config);

      struct AudioContinuationParams
      {
         std::pair<std::shared_ptr<std::vector<float>>, std::shared_ptr<std::vector<float>>> audio_to_continue;
         bool bReturnAudioToContinueInOutput = true;
      };

      std::pair<std::shared_ptr<std::vector<float>>, std::shared_ptr<std::vector<float>>> Generate(std::optional<std::string> prompt,
         std::optional<AudioContinuationParams> audio_to_continue_params,
         float total_desired_length_seconds,
         std::optional< unsigned int > seed,
         float guidance_scale = 3.f,
         int top_k = 250,
         std::optional< CallbackParams > callback_params = {},
         // How many seconds of context (counted back from the end of the audio_to_continue, or
         // from the end of what was just generated when extending past the model's max length)
         // are actually shown to the model. The remainder of the model's fixed context window is
         // zero-padded. Negative means 'use the model's full window'. It is clamped to the window
         // size of the loaded model (5s or 10s). 0 means no context at all.
         float context_seconds = -1.f);

   private:

      struct Impl;
      std::shared_ptr<Impl> _impl;

      MusicGenConfig _config;
   };
}
