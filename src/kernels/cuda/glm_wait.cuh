#pragma once
#include <cuda_runtime.h>

#if !defined(STRATA_USE_HIP)
extern "C" __device__ void __assertfail(const char*, const char*, unsigned, const char*, size_t);
#endif

namespace strata::kernels::glmf {
// A missed rendezvous invalidates the plan (and sometimes its pointers). Fail the
// context before any queued kernel can consume the previous occupant's answer.
__device__ __forceinline__ unsigned long long moe_wait_clock() {
#if defined(__HIPCC__)
    return clock64();
#else
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
#endif
}

__device__ __forceinline__ void moe_wait_poll(unsigned long long start, const char* site, const char* file,
                                               unsigned int line, unsigned timeout_s = 2) {
#if defined(__HIPCC__)
    const unsigned long long limit = (1ull << 35) * timeout_s;  // retain the HIP cycle budget
#else
    const unsigned long long limit = 1000000000ull * timeout_s;  // independent of SM clocks
#endif
    if (moe_wait_clock() - start >= limit) {
#if !defined(STRATA_USE_HIP)
        __assertfail("GPU rendezvous timed out", file, line, site, sizeof(char));
#else
        __trap();
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(256);
#endif
}

__device__ __forceinline__ void grid_barrier(unsigned long long* ctr, unsigned int nb, const char* kernel, const char* file,
                                             unsigned int line) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned long long v = atomicAdd(ctr, 1ull);
        const unsigned long long target = (v / nb + 1) * nb;
        const auto start = moe_wait_clock();
        while (*(volatile unsigned long long*) ctr < target) {
            moe_wait_poll(start, kernel, file, line);
        }
        __threadfence();
    }
    __syncthreads();
}

}  // namespace strata::kernels::glmf
