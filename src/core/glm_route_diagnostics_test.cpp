#include "glm_route_diagnostics.hpp"

#include <string>
#include <vector>

int main() {
    namespace g = strata::kernels::glmf;
    std::vector<g::MoeRequest> ring(g::kRingSize);
    std::vector<g::MoeResponse> disk(g::kCpuAnswers);
    std::vector<g::CpuAnswer> cpu(g::kCpuAnswers);
    const unsigned seq = 1 + g::kCpuAnswers;
    auto& request = ring[seq % g::kRingSize];
    request.seq = seq;
    request.layer = 7;
    request.cpu_mask = 3;
    disk[1].seq = seq;
    cpu[1].seq = seq;
    cpu[1].gpu_waiting = seq;
    cpu[1].gpu_observed = 1;    // same physical slot, previous use
    auto* out = std::tmpfile();
    if (!out) return 1;
    strata::core::print_route_slots(out, ring.data(), disk.data(), cpu.data());
    cpu[1].gpu_observed = seq;
    strata::core::print_route_slots(out, ring.data(), disk.data(), cpu.data());
    std::rewind(out);
    char line[256];
    const auto expected = std::to_string(seq);
    const std::string prefix = "  route=" + expected + " layer=7 disk_mask=0 CPU_mask=3 disk[published/waiting/observed]="
        + expected + "/0/0 CPU=" + expected + "/" + expected + "/";
    const bool ok = std::fgets(line, sizeof(line), out) && line == prefix + "1\n" &&
                    std::fgets(line, sizeof(line), out) && line == prefix + expected + "\n" &&
                    !std::fgets(line, sizeof(line), out);
    std::fclose(out);
    return ok ? 0 : 1;
}
