// Whole-application idle, wake-up, and host/device copy probes (used by tools/app_energy.py probes).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <thread>
#include <cuda_runtime.h>

#define CHECK(call)                                                                                       \
    do                                                                                                    \
    {                                                                                                     \
        const cudaError_t status_ = (call);                                                               \
        if (status_ != cudaSuccess)                                                                       \
        {                                                                                                 \
            std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status_));                 \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

using Clock = std::chrono::steady_clock;

namespace
{

__device__ unsigned long long GlobalTimer()
{
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

__global__ void SleepKernel(unsigned int* sink, const unsigned long long durationNs)
{
    const unsigned long long start = GlobalTimer();
    unsigned int iterations = 0;
    while (GlobalTimer() - start < durationNs)
    {
        asm volatile("nanosleep.u32 %0;" : : "r"(20000u));
        ++iterations;
    }
    if (iterations == 0xffffffffu)
    {
        sink[threadIdx.x] = iterations;
    }
}

double Seconds(const Clock::time_point a, const Clock::time_point b)
{
    return std::chrono::duration<double>(b - a).count();
}

void Wait(const double seconds)
{
    const auto end = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    if (seconds > 400e-6)
    {
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds - 200e-6));
    }
    while (Clock::now() < end) {}
}

int MultiProcessorCount()
{
    int device = 0;
    cudaDeviceProp properties{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&properties, device));
    return properties.multiProcessorCount;
}

struct EventTimer
{
    cudaEvent_t begin{};
    cudaEvent_t end{};
    EventTimer() { CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end)); }
    ~EventTimer() { cudaEventDestroy(begin); cudaEventDestroy(end); }

    template <typename Fn>
    double TimeSeconds(Fn&& fn)
    {
        CHECK(cudaEventRecord(begin));
        fn();
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        return ms * 1e-3;
    }
};

void FillRandom(void* host, const size_t bytes, uint32_t state)
{
    uint32_t* words = static_cast<uint32_t*>(host);
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i)
    {
        uint32_t z = (state += 0x9e3779b9u);
        z = (z ^ (z >> 16)) * 0x85ebca6bu;
        z = (z ^ (z >> 13)) * 0xc2b2ae35u;
        words[i] = z ^ (z >> 16);
    }
}

int Gap(const double kernelUs, const double gapUs, const double seconds)
{
    unsigned int* sink = nullptr;
    CHECK(cudaMalloc(&sink, 1024 * sizeof(unsigned int)));
    EventTimer timer;
    const int blocks = MultiProcessorCount() * 4;
    const auto durationNs = static_cast<unsigned long long>(kernelUs * 1e3);

    SleepKernel<<<blocks, 256>>>(sink, durationNs);
    CHECK(cudaDeviceSynchronize());

    const auto start = Clock::now();
    long launches = 0;
    double kernelS = 0.0;
    while (Seconds(start, Clock::now()) < seconds)
    {
        kernelS += timer.TimeSeconds([&]() { SleepKernel<<<blocks, 256>>>(sink, durationNs); });
        ++launches;
        if (gapUs > 0)
        {
            Wait(gapUs * 1e-6);
        }
    }

    std::printf("result probe=gap kernel_us=%g gap_us=%g launches=%ld kernel_s=%.6f wall_s=%.6f\n", kernelUs, gapUs,
        launches, kernelS, Seconds(start, Clock::now()));
    CHECK(cudaFree(sink));
    return 0;
}

int Copy(const std::string& kind, const std::string& memory, const double megabytes, const double seconds)
{
    const size_t bytes = static_cast<size_t>(megabytes * 1024.0 * 1024.0);
    const bool pinned = memory == "pinned";
    if (!pinned && memory != "pageable")
    {
        std::fprintf(stderr, "MEMORY must be pinned or pageable\n");
        return 2;
    }

    void* host = nullptr;
    if (pinned) { CHECK(cudaMallocHost(&host, bytes)); }
    else { host = std::malloc(bytes); }

    void* device = nullptr;
    void* device2 = nullptr;
    CHECK(cudaMalloc(&device, bytes));
    CHECK(cudaMalloc(&device2, bytes));
    FillRandom(host, bytes, 0x2545f491u);
    CHECK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
    FillRandom(host, bytes, 0x9e3779b9u);

    void* destination = nullptr;
    const void* source = nullptr;
    cudaMemcpyKind direction{};
    if (kind == "h2d") { destination = device; source = host; direction = cudaMemcpyHostToDevice; }
    else if (kind == "d2h") { destination = host; source = device; direction = cudaMemcpyDeviceToHost; }
    else if (kind == "d2d") { destination = device2; source = device; direction = cudaMemcpyDeviceToDevice; }
    else { std::fprintf(stderr, "KIND must be h2d, d2h or d2d\n"); return 2; }

    EventTimer timer;
    CHECK(cudaMemcpy(destination, source, bytes, direction));
    CHECK(cudaDeviceSynchronize());

    const auto start = Clock::now();
    long copies = 0;
    double copyS = 0.0;
    while (Seconds(start, Clock::now()) < seconds)
    {
        copyS += timer.TimeSeconds([&]() { CHECK(cudaMemcpy(destination, source, bytes, direction)); });
        ++copies;
    }

    std::printf("result probe=copy kind=%s memory=%s bytes=%zu copies=%ld copy_s=%.6f wall_s=%.6f\n", kind.c_str(),
        memory.c_str(), bytes, copies, copyS, Seconds(start, Clock::now()));
    if (pinned) { CHECK(cudaFreeHost(host)); } else { std::free(host); }
    CHECK(cudaFree(device));
    CHECK(cudaFree(device2));
    return 0;
}

int Context(const double beforeS, const double afterS, const double megabytes)
{
    const auto start = Clock::now();
    CHECK(cudaFree(nullptr));
    void* block = nullptr;
    if (megabytes > 0)
    {
        const size_t bytes = static_cast<size_t>(megabytes * 1024.0 * 1024.0);
        CHECK(cudaMalloc(&block, bytes));
        CHECK(cudaMemset(block, 0, bytes));
        CHECK(cudaDeviceSynchronize());
    }

    const auto created = Clock::now();
    Wait(beforeS);
    unsigned int* sink = nullptr;
    CHECK(cudaMalloc(&sink, 1024 * sizeof(unsigned int)));
    const int blocks = MultiProcessorCount() * 4;
    const auto launched = Clock::now();
    SleepKernel<<<blocks, 256>>>(sink, 500000000ull);
    CHECK(cudaDeviceSynchronize());
    const auto finished = Clock::now();
    Wait(afterS);
    std::printf("result probe=context created_s=%.6f launched_s=%.6f finished_s=%.6f exit_s=%.6f\n", Seconds(start, created),
        Seconds(start, launched), Seconds(start, finished), Seconds(start, Clock::now()));
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    if ((argc == 4 || argc == 5) && std::string(argv[1]) == "context")
    {
        return Context(std::atof(argv[2]), std::atof(argv[3]), argc == 5 ? std::atof(argv[4]) : 0.0);
    }
    if (argc == 5 && std::string(argv[1]) == "gap")
    {
        return Gap(std::atof(argv[2]), std::atof(argv[3]), std::atof(argv[4]));
    }
    if (argc == 6 && std::string(argv[1]) == "copy")
    {
        return Copy(argv[2], argv[3], std::atof(argv[4]), std::atof(argv[5]));
    }
    std::fprintf(stderr, "usage: %s gap KERNEL_US GAP_US SECONDS | copy h2d|d2h|d2d pinned|pageable MB SECONDS | "
        "context BEFORE_S AFTER_S [MB]\n", argv[0]);
    return 2;
}
