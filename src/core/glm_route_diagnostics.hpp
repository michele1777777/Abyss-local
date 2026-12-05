#pragma once
#include "strata/kernels/glm_fast.hpp"
#include <cstdio>

namespace strata::core {
inline void print_route_slots(std::FILE* out, const kernels::glmf::MoeRequest* ring,
                              const kernels::glmf::MoeResponse* disk, const kernels::glmf::CpuAnswer* cpu) {
    namespace g = kernels::glmf;
    if (!ring || !disk) return;
    unsigned last = 0;
    for (int i = 0; i < g::kRingSize; ++i) {
        const unsigned seq = ring[i].seq;
        if (seq && (!last || static_cast<int>(seq - last) > 0)) last = seq;
    }
    for (unsigned offset = 0; offset < 4 && last > offset; ++offset) {
        const unsigned seq = last - offset;
        const volatile auto& r = ring[seq % g::kRingSize];
        if (r.seq != seq) continue;
        const int layer = r.layer;
        const unsigned miss = r.miss_mask, lane = r.cpu_mask;
        if (r.seq != seq) continue;  // slot reused during the snapshot
        const auto& d = disk[seq % g::kCpuAnswers];
        const auto* c = cpu ? cpu + seq % g::kCpuAnswers : nullptr;
        std::fprintf(out, "  route=%u layer=%d disk_mask=%x CPU_mask=%x "
                     "disk[published/waiting/observed]=%u/%u/%u CPU=%u/%u/%u\n",
                     seq, layer, miss, lane, d.seq, d.gpu_waiting, d.gpu_observed,
                     c ? c->seq : 0u, c ? c->gpu_waiting : 0u, c ? c->gpu_observed : 0u);
    }
}
}
