// Sub-sector accesses and partial sector writes (probePartial).

#ifndef PARTIAL_WORDS
#define PARTIAL_WORDS (32 / WIDTH)
#endif

extern "C" __global__ void probePartial(Element* __restrict__ data, u32* __restrict__ sink, u64* __restrict__ counts,
    const u32 sectorMask, const u32 stride, const u32 activeSms, const u32 idleRatio, const u64 durationNs)
{
    PROBE_PROLOGUE(activeSms);

    constexpr u32 wordsPerSector = 32 / WIDTH;
    constexpr u32 sectorsPerIteration = UNROLL >= wordsPerSector ? UNROLL / wordsPerSector : 1;
    const u32 threads = gridDim.x * BLOCK_SIZE;
    u32 counter = blockIdx.x * BLOCK_SIZE + threadIdx.x;

#if LOAD_OP == 5
    SEED_STORE_WORDS(data);
#else
    u32 accumulator = 0;
#endif
    u64 iterations = 0;
    const u64 start = globalTimer();
    u64 now = start;
    const u32 activeNs = static_cast<u32>((static_cast<u64>(DUTY_PERIOD_NS) << 16) / (65536u + idleRatio));

    do
    {
        #pragma unroll
        for (int v = 0; v < static_cast<int>(sectorsPerIteration); ++v)
        {
            Element* const sectorData = data + static_cast<u64>((counter * stride) & sectorMask) * wordsPerSector;
            counter += threads;

            #pragma unroll
            for (int u = 0; u < static_cast<int>(PARTIAL_WORDS); ++u)
            {
                Element* const address = sectorData + u;
#if LOAD_OP == 5
                STORE();
                ADVANCE_STORE_WORDS();
#else
                WORD_VARIABLES;
                LOAD("ld.global");
                accumulator ^= WORDS;
#endif
            }
        }

        iterations += sectorsPerIteration * PARTIAL_WORDS;
        now = globalTimer();
        IdleForDutyWindow(activeNs, now);
    }
    while (now - start < durationNs);

#if LOAD_OP == 5
    PROBE_EPILOGUE(s0 ^ s1 ^ s2 ^ s3);
#else
    PROBE_EPILOGUE(accumulator);
#endif
}
