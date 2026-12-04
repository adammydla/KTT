// Constant-memory loads (probeConstant): LDC at constant L1 and L1.5 footprints.

#define CONSTANT_WORDS 16384

__constant__ u32 constantData[CONSTANT_WORDS];

extern "C" __global__ void probeConstant(u32* __restrict__ sink, u64* __restrict__ counts, u32* __restrict__ smCounters,
    const u32 constantBytes, const u32 activeSms, const u32 idleRatio, const u64 durationNs)
{
    PROBE_SLOT_PROLOGUE(activeSms);

    constexpr u32 warpsPerBlock = BLOCK_SIZE / 32;
    const u32 stripeBytes = constantBytes >> Log2(CeilPowerOfTwo(BLOCKS_PER_SM * warpsPerBlock));
    const u32 mask = stripeBytes - 1u;
    const char* const stripe = reinterpret_cast<const char*>(constantData)
        + (slot * warpsPerBlock + threadIdx.x / 32) * stripeBytes;
    u32 offset = 0;
    u32 accumulator = 0;
    BURST_TIMER_VARS();

    do
    {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
            accumulator ^= *reinterpret_cast<const u32*>(stripe + offset);
            offset = (offset + 68u) & mask;
        }

        iterations += UNROLL;
        now = globalTimer();
        IdleForDuty(idleRatio, burstIterations, burstStart, now);
    }
    while (now - start < durationNs);

    PROBE_EPILOGUE(accumulator);
}
