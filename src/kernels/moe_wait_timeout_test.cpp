// Each process checks a valid reply, then leaves an older sequence in the same slot.
// The second launch must fail its CUDA context before it consumes that slot.
#include "strata/kernels/glm_fast.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>

namespace gf = strata::kernels::glmf;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const bool cpu = std::strcmp(argv[1], "cpu") == 0;
    if (!cpu && std::strcmp(argv[1], "disk") != 0) return 2;
    gf::MoeDev d{};
    constexpr unsigned first = 1;
    unsigned* seq = nullptr;
    void* answers = nullptr;
    float* out = nullptr;
    const size_t stride = cpu ? sizeof(gf::CpuAnswer) : sizeof(gf::MoeResponse);
    if (cudaMallocManaged(&seq, 3 * sizeof(unsigned)) != cudaSuccess ||
        cudaMallocManaged(&answers, gf::kCpuAnswers * stride) != cudaSuccess ||
        cudaMallocManaged(&out, 4 * sizeof(float)) != cudaSuccess) return 1;
    std::memset(answers, 0, gf::kCpuAnswers * stride);
    std::memset(seq, 0, 3 * sizeof(unsigned));
    std::memset(out, 0, 4 * sizeof(float));
    if (cpu) {
        auto& answer = static_cast<gf::CpuAnswer*>(answers)[first];
        answer.seq = first;
        answer.part[0] = 3.0f;
        d.cpu_seq = seq;
        d.cpu_ans = answers;
    } else {
        static_cast<gf::MoeResponse*>(answers)[first].seq = first;
        d.wait_seq = seq;
        d.resp = answers;
    }
    const auto run = [&](unsigned need) {
        *seq = need;
        if (cpu) gf::moe_cpu_wait(d, 4, out, nullptr);
        else gf::moe_wait(d, 4, nullptr);
        return cudaDeviceSynchronize();
    };
    if (run(first) != cudaSuccess) return 1;
    if (cpu) {
        const auto& answer = static_cast<gf::CpuAnswer*>(answers)[first];
        if (answer.gpu_waiting || answer.gpu_observed) return 1;
        out[0] = 0.0f;
    } else {
        const auto& answer = static_cast<gf::MoeResponse*>(answers)[first];
        if (answer.gpu_waiting || answer.gpu_observed) return 1;
    }
    d.trace_routes = true;
    if (run(first) != cudaSuccess || (cpu && out[0] != 3.0f)) return 1;
    if (cpu) {
        const auto& answer = static_cast<gf::CpuAnswer*>(answers)[first];
        if (answer.gpu_waiting != first || answer.gpu_observed != first) return 1;
    } else {
        const auto& answer = static_cast<gf::MoeResponse*>(answers)[first];
        if (answer.gpu_waiting != first || answer.gpu_observed != first) return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    const cudaError_t e = run(first + gf::kCpuAnswers);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("%s stale reply: %s in %.3f s\n", argv[1], cudaGetErrorString(e), seconds);
    return e == cudaErrorAssert && seconds < 5.0 ? 0 : 1;
}
