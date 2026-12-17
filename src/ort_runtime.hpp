#pragma once

#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

namespace neudecide {

Ort::Env& shared_ort_env();

/// Thin RAII wrapper over one ONNX Runtime session with dynamic output-name discovery.
class OrtSessionWrapper {
public:
    OrtSessionWrapper(const std::string& model_path, int threads, bool allow_spinning = false);

    OrtSessionWrapper(const OrtSessionWrapper&) = delete;
    OrtSessionWrapper& operator=(const OrtSessionWrapper&) = delete;

    Ort::Session& session() { return session_; }
    const Ort::Session& session() const { return session_; }
    const Ort::MemoryInfo& mem_info() const { return mem_info_; }

    const std::vector<std::string>& output_names() const { return output_names_; }
    const std::vector<const char*>& output_name_ptrs() const { return output_name_ptrs_; }

private:
    Ort::Session session_;
    Ort::MemoryInfo mem_info_;
    std::vector<std::string> output_names_;
    std::vector<const char*> output_name_ptrs_;
};

} // namespace neudecide
