#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace neudecide {

struct AudioBuffer {
    std::vector<float> samples;  // mono float32 in [-1, 1]
    int sample_rate = 16000;
};

/// Load a PCM (8/16/24/32-bit) or IEEE float32 WAV file into mono float32 in [-1, 1].
AudioBuffer load_wav(const std::string& path);

/// Convert interleaved int16 PCM frames to mono float32 in [-1, 1].
std::vector<float> pcm16_to_mono_f32(const int16_t* samples, size_t num_frames, int channels);

/// Band-limited windowed-sinc resampler (zero-copy fast path when orig_sr == target_sr).
std::vector<float> resample_sinc(const float* in, size_t num_samples, int orig_sr, int target_sr);

} // namespace neudecide
