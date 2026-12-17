#include "ort_runtime.hpp"

#include <algorithm>
#include <thread>

namespace neudecide {

Ort::Env& shared_ort_env() {
    static Ort::Env env = []() {
        Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "neudecide_cpp");
        e.DisableTelemetryEvents();
        return e;
    }();
    return env;
}

OrtSessionWrapper::OrtSessionWrapper(const std::string& model_path, int threads, bool allow_spinning)
    : session_(nullptr),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 1;
    int t = threads > 0 ? threads : std::min(hw, 4);
    if (t < 1) t = 1;

    opts.SetIntraOpNumThreads(t);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // Default ("0") avoids busy-wait spinlocks starving TV audio/video playback threads;
    // setting allow_spinning=true ("1") reduces thread wake-up latency on dedicated hosts.
    opts.AddConfigEntry("session.intra_op.allow_spinning", allow_spinning ? "1" : "0");

    session_ = Ort::Session(shared_ort_env(), model_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_out = session_.GetOutputCount();
    output_names_.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        auto name = session_.GetOutputNameAllocated(i, alloc);
        output_names_.emplace_back(name.get());
    }
    output_name_ptrs_.reserve(output_names_.size());
    for (const auto& s : output_names_) {
        output_name_ptrs_.push_back(s.c_str());
    }
}

} // namespace neudecide
