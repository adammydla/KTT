// Dependent pointer-chase loads and independent per-thread row walks (probeLatency).

#ifndef CHAINS
#define CHAINS 1
#endif
#ifndef ROWS
#define ROWS 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && CHAINS > 4
#define LATENCY_BOUNDS __launch_bounds__(BLOCK_SIZE, BLOCKS_PER_SM)
#else
#define LATENCY_BOUNDS
#endif

extern "C" __global__ void LATENCY_BOUNDS probeLatency(const u32* __restrict__ data, u32* __restrict__ sink,
    u64* __restrict__ counts, const u32 activeSms, const u32 activeWarps, const u32 lineMask, const u32 zero,
    const u32 idleRatio, const u64 durationNs)
{
    PROBE_PROLOGUE(activeSms);

    const u32 lane = threadIdx.x % 32;
    const u32 warp = blockIdx.x * (BLOCK_SIZE / 32) + threadIdx.x / 32;
    u32 state[CHAINS];
    for (int c = 0; c < CHAINS; ++c)
    {
        state[c] = mix(warp * CHAINS + c + 1);
    }

    u32 accumulator = 0;
#if ROWS
    // Only working threads get a row (RowsWalk in ProbePlan.h). Until 2026-12-17 the idle warps' threads had one too, so with 1 of 8
    // warps working a 256 MiB footprint was a walk of 20 MiB, which the RTX 5050's 24 MiB L2 holds.
    const u32 working = min(activeWarps * 32u, static_cast<u32>(BLOCK_SIZE));
    const u32 words = (lineMask + 1u) * 32u;
    const u32 rowWords = 1u << (31 - __clz(max(words / (gridDim.x * working), 1u)));
    const u32* const row = data + static_cast<u64>(blockIdx.x * working + threadIdx.x) * rowWords;
    const u32 rowMask = Opaque(rowWords - 1u);
    u32 column = 0;
#endif
    BURST_TIMER_VARS();

    if (threadIdx.x / 32 < activeWarps)
    {
        do
        {
#if ROWS
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
            {
                u32 word;
                asm volatile("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(row + ((column + u) & rowMask)));
                accumulator ^= word;
            }
            column += UNROLL;
            iterations += UNROLL;
#else
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
            {
                #pragma unroll
                for (int c = 0; c < CHAINS; ++c)
                {
                    const u32* const address = data + static_cast<u64>((state[c] >> 6) & lineMask) * 32 + lane;
                    u32 word;
                    asm volatile("ld.global.u32 %0, [%1];" : "=r"(word) : "l"(address));
                    accumulator ^= word;
                    state[c] = state[c] * 1664525u + 1013904223u + (word & zero);
                }
            }
            iterations += UNROLL * CHAINS;
#endif
            now = globalTimer();
            IdleForDuty(idleRatio, burstIterations, burstStart, now);
        }
        while (now - start < durationNs);
    }

    PROBE_EPILOGUE(accumulator);
}
