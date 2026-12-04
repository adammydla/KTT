// Access granularity and DRAM row locality (probeScatter).

extern "C" __global__ void probeScatter(Element* __restrict__ data, u32* __restrict__ sink, u64* __restrict__ counts,
    const u32 sectorMask, const u32 runBits, const u32 stride, const u32 activeSms, const u32 idleRatio,
    const u64 durationNs)
{
    PROBE_PROLOGUE(activeSms);

    constexpr u32 threadsPerSector = 32 / WIDTH;
    constexpr u32 sectorsPerBlock = BLOCK_SIZE / threadsPerSector;
    const u32 runMask = (1u << runBits) - 1u;
    const u32 sectorsPerStep = gridDim.x * sectorsPerBlock;
    Element* const sectorData = data + threadIdx.x % threadsPerSector;
    u32 counter = blockIdx.x * sectorsPerBlock + threadIdx.x / threadsPerSector;

#if LOAD_OP == 5
    SEED_STORE_WORDS(data);
#else
    u32 accumulator = 0;
#endif
    BURST_TIMER_VARS();

    do
    {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
            const u32 sector = ((((counter >> runBits) * stride) << runBits) | (counter & runMask)) & sectorMask;
            Element* const address = sectorData + static_cast<u64>(sector) * threadsPerSector;
#if LOAD_OP == 5
            STORE();
            ADVANCE_STORE_WORDS();
#else
            WORD_VARIABLES;
            LOAD("ld.global");
            accumulator ^= WORDS;
#endif
            counter += sectorsPerStep;
        }

        iterations += UNROLL;
        now = globalTimer();
        IdleForDuty(idleRatio, burstIterations, burstStart, now);
    }
    while (now - start < durationNs);

#if LOAD_OP == 5
    PROBE_EPILOGUE(s0 ^ s1 ^ s2 ^ s3);
#else
    PROBE_EPILOGUE(accumulator);
#endif
}
