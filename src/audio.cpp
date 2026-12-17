#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace neudecide {

namespace {

uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

constexpr double kPi = 3.14159265358979323846;

} // namespace

AudioBuffer load_wav(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Cannot open WAV file: " + path);
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.size() < 44 || std::memcmp(buf.data(), "RIFF", 4) != 0 ||
        std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        throw std::runtime_error(path + ": not a valid RIFF/WAVE file");
    }

    uint16_t audio_format = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    bool have_fmt = false;

    const uint8_t* data_ptr = nullptr;
    uint32_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        const uint8_t* hdr = buf.data() + pos;
        uint32_t chunk_size = read_u32_le(hdr + 4);
        pos += 8;
        if (pos + chunk_size > buf.size()) {
            chunk_size = static_cast<uint32_t>(buf.size() - pos);
        }
        if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = read_u16_le(buf.data() + pos);
            channels = read_u16_le(buf.data() + pos + 2);
            sample_rate = read_u32_le(buf.data() + pos + 4);
            bits_per_sample = read_u16_le(buf.data() + pos + 14);
            have_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            data_ptr = buf.data() + pos;
            data_size = chunk_size;
        }
        pos += chunk_size + (chunk_size & 1u); // chunks are 2-byte aligned
    }

    if (!have_fmt || !data_ptr || channels == 0 || sample_rate == 0) {
        throw std::runtime_error(path + ": missing fmt or data chunk");
    }
    if (audio_format != 1 && audio_format != 3) {
        throw std::runtime_error(path + ": only PCM (1) or IEEE float (3) WAV is supported");
    }

    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0 || (audio_format == 1 && bytes_per_sample > 4) ||
        (audio_format == 3 && bytes_per_sample != 4)) {
        throw std::runtime_error(path + ": unsupported bits_per_sample=" + std::to_string(bits_per_sample));
    }

    const size_t frame_bytes = bytes_per_sample * channels;
    const size_t num_frames = data_size / frame_bytes;
    AudioBuffer out;
    out.sample_rate = static_cast<int>(sample_rate);
    out.samples.resize(num_frames);

    const float inv_ch = 1.0f / static_cast<float>(channels);
    for (size_t i = 0; i < num_frames; ++i) {
        float sum = 0.0f;
        const uint8_t* frame = data_ptr + i * frame_bytes;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = frame + c * bytes_per_sample;
            float s = 0.0f;
            if (audio_format == 3) {
                std::memcpy(&s, p, sizeof(float));
            } else if (bytes_per_sample == 1) {
                s = (static_cast<float>(p[0]) - 128.0f) / 128.0f;
            } else if (bytes_per_sample == 2) {
                int16_t v = static_cast<int16_t>(read_u16_le(p));
                s = static_cast<float>(v) / 32768.0f;
            } else if (bytes_per_sample == 3) {
                int32_t v = static_cast<int32_t>(p[0]) |
                            (static_cast<int32_t>(p[1]) << 8) |
                            (static_cast<int32_t>(p[2]) << 16);
                if (v >= (1 << 23)) v -= (1 << 24);
                s = static_cast<float>(v) / static_cast<float>(1 << 23);
            } else if (bytes_per_sample == 4) {
                int32_t v = static_cast<int32_t>(read_u32_le(p));
                s = static_cast<float>(v) / 2147483648.0f;
            }
            sum += s;
        }
        out.samples[i] = sum * inv_ch;
    }
    return out;
}

std::vector<float> pcm16_to_mono_f32(const int16_t* samples, size_t num_frames, int channels) {
    if (channels < 1) {
        throw std::invalid_argument("channels must be >= 1");
    }
    std::vector<float> out(num_frames);
    if (channels == 1) {
        constexpr float scale = 1.0f / 32768.0f;
        for (size_t i = 0; i < num_frames; ++i) {
            out[i] = static_cast<float>(samples[i]) * scale;
        }
        return out;
    }
    const float scale = 1.0f / (32768.0f * static_cast<float>(channels));
    for (size_t i = 0; i < num_frames; ++i) {
        int32_t sum = 0;
        const int16_t* frame = samples + i * static_cast<size_t>(channels);
        for (int c = 0; c < channels; ++c) {
            sum += frame[c];
        }
        out[i] = static_cast<float>(sum) * scale;
    }
    return out;
}

std::vector<float> resample_sinc(const float* in, size_t num_samples, int orig_sr, int target_sr) {
    if (num_samples == 0) {
        return {};
    }
    if (orig_sr == target_sr) {
        return std::vector<float>(in, in + num_samples);
    }
    const double ratio = static_cast<double>(target_sr) / static_cast<double>(orig_sr);
    const size_t out_len = static_cast<size_t>(std::llround(static_cast<double>(num_samples) * ratio));
    if (out_len == 0) {
        return {};
    }

    // Windowed-sinc (Hann window) with anti-aliasing cutoff when downsampling.
    constexpr int kHalfWidth = 16;
    const double cutoff = std::min(1.0, ratio);
    const double filter_radius = static_cast<double>(kHalfWidth) / cutoff;

    std::vector<float> out(out_len, 0.0f);
    const double step = static_cast<double>(orig_sr) / static_cast<double>(target_sr);
    for (size_t i = 0; i < out_len; ++i) {
        const double center = static_cast<double>(i) * step;
        const int left = std::max(0, static_cast<int>(std::ceil(center - filter_radius)));
        const int right = std::min(static_cast<int>(num_samples) - 1,
                                   static_cast<int>(std::floor(center + filter_radius)));
        double acc = 0.0;
        double wsum = 0.0;
        for (int j = left; j <= right; ++j) {
            const double dx = static_cast<double>(j) - center;
            const double x = dx * cutoff;
            const double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double win = 0.5 * (1.0 + std::cos(kPi * dx / filter_radius));
            const double w = sinc * win;
            acc += static_cast<double>(in[j]) * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-12) ? static_cast<float>(acc / wsum) : 0.0f;
    }
    return out;
}

} // namespace neudecide
