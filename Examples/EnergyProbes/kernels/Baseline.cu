// Sleep baseline (probeSleep) and high-issue spin reference (probeSpin).

extern "C" __global__ void probeSleep(u32* __restrict__ sink, u64* __restrict__ counts, const u32 activeSms,
    const u64 durationNs)
{
    PROBE_PROLOGUE(activeSms);
    u64 iterations = 0;
    const u64 start = globalTimer();
    u64 now = start;

    do
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("nanosleep.u32 %0;" : : "r"(100000u));
#endif
        ++iterations;
        now = globalTimer();
    }
    while (now - start < durationNs);

    PROBE_EPILOGUE(static_cast<u32>(iterations));
}

extern "C" __global__ void probeSpin(u32* __restrict__ sink, u64* __restrict__ counts, const u64 durationNs)
{
    __shared__ u64 blockCount;
    countLaunch(counts);
    if (threadIdx.x == 0)
    {
        blockCount = 0;
    }
    __syncthreads();

    u64 iterations = 0;
    const u64 start = globalTimer();
    u64 now = start;

    do
    {
        ++iterations;
        now = globalTimer();
    }
    while (now - start < durationNs);

    PROBE_EPILOGUE(static_cast<u32>(iterations));
}
