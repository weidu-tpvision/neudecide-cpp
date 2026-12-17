#include "ort_runtime.hpp"

#include <cstdlib>
#include <thread>

namespace neudecide {

Ort::Env& shared_ort_env() {
    static Ort::Env env = []() {
        setenv("ORT_DISABLE_TELEMETRY", "1", 0);
        Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "neudecide_cpp");
        e.DisableTelemetryEvents();
        return e;
    }();
    return env;
}

OrtSessionWrapper::OrtSessionWrapper(const std::string& model_path, int threads)
    : session_(nullptr),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    int t = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
    if (t < 1) t = 1;
    opts.SetIntraOpNumThreads(t);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // Avoid busy-wait spinlocks starving TV audio/video playback threads.
    opts.AddConfigEntry("session.intra_op.allow_spinning", "0");

    session_ = Ort::Session(shared_ort_env(), model_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    size_t n_out = session_.GetOutputCount();
    output_names_.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        auto name = session_.GetOutputNameAllocated(i, alloc);
        output_names_.emplace_back(name.get());
    }
}

std::vector<const char*> OrtSessionWrapper::output_name_ptrs() const {
    std::vector<const char*> ptrs;
    ptrs.reserve(output_names_.size());
    for (const auto& s : output_names_) {
        ptrs.push_back(s.c_str());
    }
    return ptrs;
}

} // namespace neudecide
