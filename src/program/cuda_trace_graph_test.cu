#include "strata/core/progress.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <string>

void install_cuda_flight_recorder();
__global__ void increment(int* x) { ++*x; }

int main() {
    install_cuda_flight_recorder();
    auto& hooks = strata::core::gpu_debug();
    if (!hooks.init || !hooks.init(0)) return 1;
    int* value = nullptr;
    cudaStream_t main_stream, side;
    cudaEvent_t fork, join;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    if (cudaMallocManaged(&value, sizeof(int)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join, cudaEventDisableTiming) != cudaSuccess) return 1;
    *value = 0;
    if (cudaStreamBeginCapture(main_stream, cudaStreamCaptureModeGlobal) != cudaSuccess ||
        cudaEventRecord(fork, main_stream) != cudaSuccess ||
        cudaStreamWaitEvent(side, fork, 0) != cudaSuccess) return 1;
    hooks.layer(side, "test/side", 7);
    increment<<<1, 1, 0, side>>>(value);
    if (cudaEventRecord(join, side) != cudaSuccess || cudaStreamWaitEvent(main_stream, join, 0) != cudaSuccess ||
        cudaStreamEndCapture(main_stream, &graph) != cudaSuccess ||
        cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) return 1;
    for (int i = 0; i < 2; ++i) {
        if (cudaGraphLaunch(exec, main_stream) != cudaSuccess || cudaStreamSynchronize(main_stream) != cudaSuccess)
            return 1;
    }
    if (*value != 2) return 1;
    auto* out = std::tmpfile();
    if (!out) return 1;
    hooks.report(out);
    std::rewind(out);
    std::string log;
    char line[512];
    while (std::fgets(line, sizeof(line), out)) log += line;
    std::fclose(out);
    return log.find("phase=test/side layer=7") != std::string::npos &&
           log.find("increment") != std::string::npos &&
           log.find("GPU=graph replay completed") != std::string::npos ? 0 : 1;
}
