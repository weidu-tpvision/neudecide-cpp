#include "audio.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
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
constexpr int kHalfWidth = 16;
constexpr int kMaxExactPhases = 1024;

struct PolyphaseRow {
    int k_min = 0;
    int taps = 0;
    std::vector<float> norm; // pre-normalized weights for interior fast path
    std::vector<float> raw;  // unnormalized weights for boundary renormalization
};

struct SincFilterBank {
    int orig_sr = 0;
    int target_sr = 0;
    int up = 1;
    int down = 1;
    bool exact_rational = true;
    std::vector<PolyphaseRow> phases;
};

const SincFilterBank& get_filter_bank(int orig_sr, int target_sr) {
    thread_local SincFilterBank cached;
    if (cached.orig_sr == orig_sr && cached.target_sr == target_sr && !cached.phases.empty()) {
        return cached;
    }

    SincFilterBank bank;
    bank.orig_sr = orig_sr;
    bank.target_sr = target_sr;

    const int g = std::gcd(orig_sr, target_sr);
    bank.up = target_sr / g;
    bank.down = orig_sr / g;
    bank.exact_rational = (bank.up <= kMaxExactPhases);
    const int num_phases = bank.exact_rational ? bank.up : kMaxExactPhases;

    const double ratio = static_cast<double>(target_sr) / static_cast<double>(orig_sr);
    const double cutoff = std::min(1.0, ratio);
    const double filter_radius = static_cast<double>(kHalfWidth) / cutoff;

    bank.phases.resize(static_cast<size_t>(num_phases));
    for (int p = 0; p < num_phases; ++p) {
        const double frac = static_cast<double>(p) / static_cast<double>(num_phases);
        const int k_min = static_cast<int>(std::ceil(frac - filter_radius));
        const int k_max = static_cast<int>(std::floor(frac + filter_radius));
        const int taps = std::max(0, k_max - k_min + 1);

        PolyphaseRow row;
        row.k_min = k_min;
        row.taps = taps;
        row.raw.resize(static_cast<size_t>(taps));
        row.norm.resize(static_cast<size_t>(taps));

        double wsum = 0.0;
        std::vector<double> tmp(static_cast<size_t>(taps));
        for (int t = 0; t < taps; ++t) {
            const double dx = static_cast<double>(k_min + t) - frac;
            const double x = dx * cutoff;
            const double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(kPi * x) / (kPi * x);
            const double win = 0.5 * (1.0 + std::cos(kPi * dx / filter_radius));
            const double w = sinc * win;
            tmp[static_cast<size_t>(t)] = w;
            row.raw[static_cast<size_t>(t)] = static_cast<float>(w);
            wsum += w;
        }
        const double inv_wsum = (wsum > 1e-12) ? (1.0 / wsum) : 0.0;
        for (int t = 0; t < taps; ++t) {
            row.norm[static_cast<size_t>(t)] = static_cast<float>(tmp[static_cast<size_t>(t)] * inv_wsum);
        }
        bank.phases[static_cast<size_t>(p)] = std::move(row);
    }

    cached = std::move(bank);
    return cached;
}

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
    size_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= buf.size()) {
        const uint8_t* hdr = buf.data() + pos;
        const uint32_t raw_chunk_size = read_u32_le(hdr + 4);
        pos += 8;
        // Overflow-safe clamp on 32-bit targets (where sizeof(size_t) == 4).
        const size_t rem = buf.size() - pos;
        const size_t chunk_size = (static_cast<size_t>(raw_chunk_size) > rem)
                                      ? rem
                                      : static_cast<size_t>(raw_chunk_size);

        if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = read_u16_le(buf.data() + pos);
            channels = read_u16_le(buf.data() + pos + 2);
            sample_rate = read_u32_le(buf.data() + pos + 4);
            bits_per_sample = read_u16_le(buf.data() + pos + 14);
            // Support WAVE_FORMAT_EXTENSIBLE (0xFFFE) PCM / IEEE float subformats.
            if (audio_format == 0xFFFE && chunk_size >= 40) {
                static constexpr uint8_t kKsGuidTail[14] = {
                    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80,
                    0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71};
                if (std::memcmp(buf.data() + pos + 26, kKsGuidTail, 14) == 0) {
                    audio_format = read_u16_le(buf.data() + pos + 24);
                }
            }
            have_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            data_ptr = buf.data() + pos;
            data_size = chunk_size;
        }
        const size_t pad = ((chunk_size & 1u) != 0 && chunk_size < rem) ? 1u : 0u;
        pos += chunk_size + pad;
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
                uint32_t bits = read_u32_le(p);
                std::memcpy(&s, &bits, sizeof(float));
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
    if (num_frames == 0) {
        return {};
    }
    if (!samples) {
        throw std::invalid_argument("samples pointer is null");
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
    if (orig_sr <= 0 || target_sr <= 0) {
        throw std::invalid_argument("sample rates must be > 0");
    }
    if (num_samples == 0) {
        return {};
    }
    if (!in) {
        throw std::invalid_argument("input audio pointer is null");
    }
    if (orig_sr == target_sr) {
        return std::vector<float>(in, in + num_samples);
    }

    const double ratio = static_cast<double>(target_sr) / static_cast<double>(orig_sr);
    const size_t out_len = static_cast<size_t>(std::llround(static_cast<double>(num_samples) * ratio));
    if (out_len == 0) {
        return {};
    }

    const SincFilterBank& bank = get_filter_bank(orig_sr, target_sr);
    const size_t num_phases = bank.phases.size();
    const double step = static_cast<double>(orig_sr) / static_cast<double>(target_sr);
    const int64_t n_in = static_cast<int64_t>(num_samples);

    std::vector<float> out(out_len);
    for (size_t i = 0; i < out_len; ++i) {
        int64_t base = 0;
        size_t phase_idx = 0;
        if (bank.exact_rational) {
            const uint64_t prod = static_cast<uint64_t>(i) * static_cast<uint64_t>(bank.down);
            base = static_cast<int64_t>(prod / static_cast<uint64_t>(bank.up));
            phase_idx = static_cast<size_t>(prod % static_cast<uint64_t>(bank.up));
        } else {
            const double center = static_cast<double>(i) * step;
            base = static_cast<int64_t>(std::floor(center));
            const double frac = center - static_cast<double>(base);
            size_t p = static_cast<size_t>(frac * static_cast<double>(num_phases) + 0.5);
            if (p >= num_phases) {
                ++base;
                p = 0;
            }
            phase_idx = p;
        }

        const PolyphaseRow& row = bank.phases[phase_idx];
        const int64_t first = base + row.k_min;
        const int64_t last = first + row.taps - 1;

        if (first >= 0 && last < n_in) {
            const float* __restrict src = in + first;
            const float* __restrict wt = row.norm.data();
            const int taps = row.taps;
            float acc = 0.0f;
            for (int t = 0; t < taps; ++t) {
                acc += src[t] * wt[t];
            }
            out[i] = acc;
        } else {
            const int t_start = (first < 0) ? static_cast<int>(-first) : 0;
            const int t_end = (last >= n_in) ? static_cast<int>(n_in - first) : row.taps;
            float acc = 0.0f;
            float wsum = 0.0f;
            for (int t = t_start; t < t_end; ++t) {
                const float w = row.raw[static_cast<size_t>(t)];
                acc += in[first + t] * w;
                wsum += w;
            }
            out[i] = (wsum > 1e-12f) ? (acc / wsum) : 0.0f;
        }
    }
    return out;
}

} // namespace neudecide
