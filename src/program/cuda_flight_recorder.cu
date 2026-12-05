#include "../core/glm_route_diagnostics.hpp"
// Linux CUDA runtime interposition for the Abyss executable. Markers travel in the
// workload's stream, including during graph capture/replay. The watchdog reads
// ordinary mapped host memory; it never queries a stuck CUDA context.
#include "strata/core/progress.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __real_cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**);
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __real_cudaMemsetAsync(void*, int, size_t, cudaStream_t);
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);

extern "C" cudaError_t __real_cudaDeviceSynchronize();
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t);

namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned streams_per_device = 128;
enum Field : unsigned { operation, phase };
struct alignas(32) Mark { volatile unsigned long long value[2]; volatile unsigned long long timestamp; };
struct Stream {
    cudaStream_t stream;
    Mark* host;
    Mark* device;
    unsigned submitted = 0;
    unsigned long long last_timestamp = 0;
    Clock::time_point changed{};
    bool reported = false;
};
struct Device {
    Mark* host = nullptr;
    Mark* device = nullptr;
    std::map<cudaStream_t, Stream> streams;
    bool warned = false;
    std::map<const strata::kernels::glmf::MoeRequest*, std::pair<const strata::kernels::glmf::MoeResponse*, const strata::kernels::glmf::CpuAnswer*>> routes;
};
struct HostWait {
    const char* name;
    void* handle;
    Clock::time_point start;
    bool reported = false;
};
struct Recorder {
    std::mutex mutex;
    std::map<std::thread::id, HostWait> waits;
    std::map<int, Device> devices;
    std::map<const void*, unsigned> kernels;
    std::map<std::string, unsigned> labels;
    std::vector<std::string> names{"none"};
};
// Process lifetime: captured graphs can outlive the stream that created them.
Recorder& recorder() { static auto* r = new Recorder; return *r; }
bool enabled = false;
std::atomic<bool> ready{false};

__global__ void write_mark(Mark* slot, unsigned field, unsigned long long value) {
    unsigned long long timestamp;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timestamp));
    slot->value[field] = value;
    slot->timestamp = timestamp;
    __threadfence_system();
}

bool init_device(int device) {
    auto& r = recorder();
    { std::lock_guard<std::mutex> lock(r.mutex); if (r.devices.count(device)) return true; }
    Device d;
    const size_t bytes = streams_per_device * sizeof(Mark);
    if (cudaHostAlloc(&d.host, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(&d.device, d.host, 0) != cudaSuccess) {
        cudaFreeHost(d.host);
        return false;
    }
    std::memset(d.host, 0, bytes);
    bool inserted;
    { std::lock_guard<std::mutex> lock(r.mutex); inserted = r.devices.emplace(device, d).second; }
    ready.store(true, std::memory_order_release);
    if (!inserted) cudaFreeHost(d.host);
    else std::fprintf(stderr, "GPU trace: CUDA%d recording stream checkpoints (kernel, copy, graph, layer)\n", device);
    return true;
}

unsigned named(Recorder& r, const char* name) {
    const auto result = r.labels.emplace(name, static_cast<unsigned>(r.names.size()));
    if (result.second) r.names.emplace_back(name);
    return result.first->second;
}
struct Ticket { Mark* device = nullptr; unsigned id = 0; };

Ticket ticket(cudaStream_t stream, const char* name, const void* kernel = nullptr) {
    if (!ready.load(std::memory_order_acquire)) return {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) return {};
    auto& r = recorder();
    // Name resolution can enter the driver. Do it outside the registry lock so
    // the watchdog can still report all previously registered checkpoints.
    if (kernel) {
        bool missing;
        { std::lock_guard<std::mutex> lock(r.mutex); missing = !r.kernels.count(kernel); }
        if (missing) {
            const char* symbol = nullptr;
            if (cudaFuncGetName(&symbol, kernel) == cudaSuccess && symbol) name = symbol;
            std::lock_guard<std::mutex> lock(r.mutex);
            r.kernels.emplace(kernel, named(r, name));
        }
    }
    std::lock_guard<std::mutex> lock(r.mutex);
    auto it = r.devices.find(dev);
    if (it == r.devices.end()) return {};
    Device& d = it->second;
    auto s = d.streams.find(stream);
    if (s == d.streams.end()) {
        const auto n = d.streams.size();
        if (n == streams_per_device) {
            if (!d.warned) std::fprintf(stderr, "GPU trace: CUDA%d stream table full; new streams untraced\n", dev);
            d.warned = true;
            return {};
        }
        s = d.streams.emplace(stream, Stream{stream, d.host + n, d.device + n, 0}).first;
    }
    unsigned id = kernel ? r.kernels.at(kernel) : named(r, name);
    s->second.submitted = id;
    return {s->second.device, id};
}

cudaError_t mark(cudaStream_t stream, Ticket t, Field field, unsigned detail) {
    if (!t.device) return cudaSuccess;
    unsigned f = field;
    unsigned long long value = (static_cast<unsigned long long>(t.id) << 32) | detail;
    void* args[] = {&t.device, &f, &value};
    return __real_cudaLaunchKernel(reinterpret_cast<const void*>(write_mark), dim3(1), dim3(1), args, 0, stream);
}
void report(std::FILE* out);

cudaError_t report_failure(const char* operation_name, cudaError_t status) {
    // CUDA can surface an earlier device assertion on any subsequent runtime call.
    static std::atomic<bool> reported{false};
    if (enabled && status != cudaSuccess && !reported.exchange(true)) {
        std::fprintf(stderr, "GPU trace: first CUDA error %d returned by %s\n", int(status), operation_name);
        report(stderr);
    }
    return status;
}
template <typename F> cudaError_t traced(cudaStream_t s, const char* name, const void* kernel, F fn) {
    if (!enabled) return fn();
    const auto t = ticket(s, name, kernel);
    auto e = mark(s, t, operation, 1);
    if (e == cudaSuccess) e = fn();
    if (e == cudaSuccess) e = mark(s, t, operation, 2);
    return report_failure(name, e);
}

void layer(void* stream, const char* stage, int il) {
    auto s = static_cast<cudaStream_t>(stream);
    if (mark(s, ticket(s, stage), phase, static_cast<unsigned>(il)) != cudaSuccess)
        std::fprintf(stderr, "GPU trace: could not enqueue %s layer %d\n", stage, il);
}
void bind_routes(int dev, const void* ring, const void* disk, const void* cpu) {
    namespace g = strata::kernels::glmf;
    auto& r = recorder();
    std::lock_guard<std::mutex> lock(r.mutex);
    auto device = r.devices.find(dev);
    if (device == r.devices.end()) return;
    auto& entries = device->second.routes;
    auto key = static_cast<const g::MoeRequest*>(ring);
    if (!disk) entries.erase(key);
    else entries[key] = {static_cast<const g::MoeResponse*>(disk), static_cast<const g::CpuAnswer*>(cpu)};
}
void report(std::FILE* out) {
    auto& r = recorder();
    std::lock_guard<std::mutex> lock(r.mutex);
    const auto name = [&](unsigned id) { return id < r.names.size() ? r.names[id].c_str() : "invalid"; };
    for (const auto& wait : r.waits) {
        const auto& w = wait.second;
        const double seconds = std::chrono::duration<double>(Clock::now() - w.start).count();
        std::fprintf(out, "GPU trace: host in %s(%p) for %.1f s\n", w.name, w.handle, seconds);
    }
    for (const auto& device : r.devices) for (const auto& stream : device.second.streams) {
        const Stream& s = stream.second;
        const auto op = s.host->value[operation], ph = s.host->value[phase];
        std::fprintf(out, "GPU trace CUDA%d stream %p: phase=%s layer=%d GPU=%s %s; last host submission=%s\n",
                     device.first, static_cast<void*>(s.stream), name(ph >> 32), ph ? static_cast<int>(ph) : -1,
                     name(op >> 32), !op ? "unseen" : static_cast<unsigned>(op) == 1 ? "entered" : "completed",
                     name(s.submitted));
    }
    for (const auto& device : r.devices) for (const auto& view : device.second.routes)
        strata::core::print_route_slots(out, view.first, view.second.first, view.second.second);
    std::fflush(out);
}
// This observer also runs outside serve mode, where there is no request watchdog.
// A new timestamp distinguishes consecutive executions of the same captured node.
void observe() {
    auto& r = recorder();
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const auto now = Clock::now();
        bool stalled = false;
        {
            std::lock_guard<std::mutex> lock(r.mutex);
            for (auto& entry : r.waits) {
                auto& w = entry.second;
                if (!w.reported && now - w.start >= std::chrono::seconds(10)) {
                    w.reported = true;
                    stalled = true;
                }
            }
            for (auto& device : r.devices) for (auto& entry : device.second.streams) {
                auto& s = entry.second;
                const auto stamp = s.host->timestamp;
                if (stamp != s.last_timestamp) {
                    s.last_timestamp = stamp;
                    s.changed = now;
                    s.reported = false;
                } else if (stamp && !s.reported && static_cast<unsigned>(s.host->value[operation]) == 1 &&
                           now - s.changed >= std::chrono::seconds(10)) {
                    s.reported = true;
                    stalled = true;
                }
            }
        }
        if (stalled) {
            std::fprintf(stderr, "GPU trace: CUDA operation pending for at least 10 s\n");
            report(stderr);
        }
    }
}

template <typename F> cudaError_t host_wait(const char* name, void* handle, F fn) {
    if (!enabled) return fn();
    auto& r = recorder();
    const auto id = std::this_thread::get_id();
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        r.waits.emplace(id, HostWait{name, handle, Clock::now()});
    }
    const auto status = fn();
    {
        std::lock_guard<std::mutex> lock(r.mutex);
        r.waits.erase(id);
    }
    return report_failure(name, status);
}
} // namespace

void install_cuda_flight_recorder() {
    enabled = true;
    std::thread(observe).detach();
    strata::core::gpu_debug().init = &init_device;
    strata::core::gpu_debug().layer = &layer;
    strata::core::gpu_debug().routes = &bind_routes;
    strata::core::gpu_debug().report = &report;
}
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** a, size_t n, cudaStream_t s) {
    return traced(s, "kernel", f, [&]{ return __real_cudaLaunchKernel(f,g,b,a,n,s); });
}
extern "C" cudaError_t __wrap_cudaLaunchKernelExC(const cudaLaunchConfig_t* c, const void* f, void** a) {
    if (!c) return __real_cudaLaunchKernelExC(c,f,a);
    return traced(c->stream, "extended kernel", f, [&]{ return __real_cudaLaunchKernelExC(c,f,a); });
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind k, cudaStream_t s) {
    const char* label = k == cudaMemcpyDeviceToDevice ? "memcpy D2D" : k == cudaMemcpyHostToDevice ? "memcpy H2D" :
                        k == cudaMemcpyDeviceToHost ? "memcpy D2H" : "memcpy";
    return traced(s, label, nullptr, [&]{ return __real_cudaMemcpyAsync(dst,src,n,k,s); });
}
extern "C" cudaError_t __wrap_cudaMemsetAsync(void* dst, int v, size_t n, cudaStream_t s) {
    return traced(s, "memset", nullptr, [&]{ return __real_cudaMemsetAsync(dst,v,n,s); });
}
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t s) {
    return traced(s, "graph replay", nullptr, [&]{ return __real_cudaGraphLaunch(graph,s); });
}
extern "C" cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t event, unsigned flags) {
    // A wait can join a stream to an existing capture. Never launch before that join.
    auto e = __real_cudaStreamWaitEvent(s,event,flags);
    if (enabled && e == cudaSuccess) e = mark(s,ticket(s,"event wait"),operation,2);
    return report_failure("cudaStreamWaitEvent", e);
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    return host_wait("cudaDeviceSynchronize", nullptr, [] { return __real_cudaDeviceSynchronize(); });
}
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    return host_wait("cudaStreamSynchronize", stream, [&] { return __real_cudaStreamSynchronize(stream); });
}
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
    return host_wait("cudaEventSynchronize", event, [&] { return __real_cudaEventSynchronize(event); });
}
