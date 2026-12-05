#include "cuda/glm_wait.cuh"

#include <chrono>
#include <cstdio>

__global__ void rendezvous(unsigned long long* counter, unsigned participants) {
    strata::kernels::glmf::grid_barrier(counter, participants, __func__, __FILE__, __LINE__);
    strata::kernels::glmf::grid_barrier(counter, participants, __func__, __FILE__, __LINE__);
}

int main() {
    unsigned long long* counter = nullptr;
    if (cudaMallocManaged(&counter, sizeof(*counter)) != cudaSuccess) return 1;
    *counter = 0;
    rendezvous<<<2, 32>>>(counter, 2);
    if (cudaDeviceSynchronize() != cudaSuccess || *counter != 4) return 1;

    // Leave the second participant absent. The device assertion poisons only this test's context.
    const auto start = std::chrono::steady_clock::now();
    rendezvous<<<1, 32>>>(counter, 2);
    const auto status = cudaDeviceSynchronize();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("missing barrier participant: %s in %.3f s\n", cudaGetErrorString(status), seconds);
    return status == cudaErrorAssert && seconds < 5.0 ? 0 : 1;
}
