#include "neudecide.hpp"
#include "nlohmann/json.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

double read_peak_rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " <model_dir> <audio.wav> <tools.json> [options]\n"
        << "Options:\n"
        << "  --variant NAME        Model variant from config.json (default: q4)\n"
        << "  --threads N           ORT encoder intra-op threads (default: min(hw_concurrency, 4))\n"
        << "  --decoder-threads N   ORT decoder intra-op threads (default: 1, or 2 with --allow-spinning)\n"
        << "  --allow-spinning      Enable ORT thread spin-waiting for lower latency on dedicated hosts\n"
        << "  --no-constrain        Disable grammar-constrained decoding\n"
        << "  --strict-enums        Enforce JSON Schema enum values in grammar FSM\n"
        << "  --repeat N            Run inference N times for warm timing (default: 1)\n"
        << "  --json-only           Print only the JSON array of calls to stdout\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        print_usage(argv[0]);
        return 2;
    }

    std::string model_dir = argv[1];
    std::string audio_path = argv[2];
    std::string tools_path = argv[3];

    neudecide::Config cfg;
    int repeat = 1;
    bool json_only = false;

    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--variant" && i + 1 < argc) {
            cfg.variant = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if (arg == "--decoder-threads" && i + 1 < argc) {
            cfg.decoder_threads = std::stoi(argv[++i]);
        } else if (arg == "--allow-spinning") {
            cfg.allow_spinning = true;
        } else if (arg == "--no-constrain") {
            cfg.constrained = false;
        } else if (arg == "--strict-enums") {
            cfg.strict_enums = true;
        } else if (arg == "--repeat" && i + 1 < argc) {
            repeat = std::max(1, std::stoi(argv[++i]));
        } else if (arg == "--json-only") {
            json_only = true;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    try {
        std::ifstream tf(tools_path);
        if (!tf) {
            std::cerr << "Error: cannot open tools file: " << tools_path << "\n";
            return 1;
        }
        std::string tools_json((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());

        auto t_load = std::chrono::steady_clock::now();
        neudecide::NeuDecideEngine engine(model_dir, cfg);
        double load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_load)
                             .count();

        std::vector<neudecide::ToolCall> calls;
        neudecide::Timings last_timings;
        for (int r = 0; r < repeat; ++r) {
            calls = engine.generate_from_wav(audio_path, tools_json, &last_timings);
        }

        nlohmann::json out = nlohmann::json::array();
        for (const auto& c : calls) {
            out.push_back({
                {"name", c.name},
                {"arguments", nlohmann::json::parse(c.arguments_json)},
            });
        }
        std::cout << out.dump(2) << "\n";

        if (!json_only) {
            std::fprintf(stderr,
                         "[neudecide] load=%.1fms | prep=%.1fms audio_enc=%.1fms tool_enc=%.1fms "
                         "decode=%.1fms (%d tok) total=%.1fms | peak_rss=%.1fMB\n",
                         load_ms,
                         last_timings.audio_prep_ms,
                         last_timings.audio_enc_ms,
                         last_timings.tool_enc_ms,
                         last_timings.decode_ms,
                         last_timings.output_tokens,
                         last_timings.total_ms,
                         read_peak_rss_mb());
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
