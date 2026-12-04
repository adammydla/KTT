// Shared-memory conflict-free accesses (probeShared), bank conflicts, and warp broadcasts (probeSharedBanks).

#ifndef SMEM_BYTES
#define SMEM_BYTES 8192
#endif
#ifndef SHARED_OP
#define SHARED_OP 0
#endif
#ifndef SHARED_WIDTH
#define SHARED_WIDTH 4
#endif
#ifndef SHARED_GROUP
#define SHARED_GROUP 1
#endif

extern "C" __global__ void probeShared(u32* __restrict__ sink, u64* __restrict__ counts, const u32 activeSms,
    const u32 idleRatio, const u32 payloadMask, const u64 durationNs)
{
    __shared__ uint4 buffer[SMEM_BYTES / 16];
    __shared__ u64 blockCount;
    countLaunch(counts);
    if (!smActive(activeSms))
    {
        return;
    }

    const u32 mask = Opaque(SMEM_BYTES / 16 - 1);
    for (u32 i = threadIdx.x; i <= mask; i += BLOCK_SIZE)
    {
        const u32 seed = (blockIdx.x * (mask + 1u) + i) * 4u;
        uint4 value;
        value.x = mix(seed) & payloadMask;
        value.y = mix(seed + 1u) & payloadMask;
        value.z = mix(seed + 2u) & payloadMask;
        value.w = mix(seed + 3u) & payloadMask;
        buffer[i] = value;
    }

    if (threadIdx.x == 0)
    {
        blockCount = 0;
    }
    __syncthreads();

    u64 sharedBase;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sharedBase) : "l"(buffer));

#if SHARED_OP == 2
    const u32 wordMask = Opaque(SMEM_BYTES / 4 - 1);
    u32 index = threadIdx.x & wordMask;
#else
    u32 index = threadIdx.x & mask;
#endif
#if SHARED_OP == 1 || SHARED_OP == 2
    const uint4 seed = buffer[threadIdx.x & mask];
    u32 s0 = seed.x, s1 = seed.y, s2 = seed.z, s3 = seed.w;
#else
    u32 accumulator = 0;
#endif
    BURST_TIMER_VARS();

    do
    {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
#if SHARED_OP == 2
            const u64 address = sharedBase + static_cast<u64>(index) * 4ull;
            asm volatile("red.shared.add.u32 [%0], %1;" : : "l"(address), "r"(s0));
            ADVANCE_STORE_WORDS();
            index = (index + BLOCK_SIZE) & wordMask;
#else
            const u64 address = sharedBase + static_cast<u64>(index) * 16ull;
#if SHARED_OP == 1
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" : : "l"(address), "r"(s0), "r"(s1), "r"(s2), "r"(s3));
            ADVANCE_STORE_WORDS();
#else
            u32 x, y, z, w;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(address));
            accumulator ^= x ^ y ^ z ^ w;
#endif
            index = (index + BLOCK_SIZE) & mask;
#endif
        }

        iterations += UNROLL;
        now = globalTimer();
        IdleForDuty(idleRatio, burstIterations, burstStart, now);
    }
    while (now - start < durationNs);

#if SHARED_OP == 1 || SHARED_OP == 2
    PROBE_EPILOGUE(s0 ^ s1 ^ s2 ^ s3);
#else
    PROBE_EPILOGUE(accumulator);
#endif
}

extern "C" __global__ void probeSharedBanks(u32* __restrict__ sink, u64* __restrict__ counts, const u32 ways,
    const u32 activeSms, const u32 idleRatio, const u32 payloadMask, const u64 durationNs)
{
    __shared__ u32 words[SMEM_BYTES / 4];
    __shared__ u64 blockCount;
    countLaunch(counts);
    if (!smActive(activeSms))
    {
        return;
    }

    const u32 mask = Opaque(SMEM_BYTES / 4 - 1);
    for (u32 i = threadIdx.x; i <= mask; i += BLOCK_SIZE)
    {
        words[i] = mix(blockIdx.x * (mask + 1u) + i) & payloadMask;
    }

    if (threadIdx.x == 0)
    {
        blockCount = 0;
    }
    __syncthreads();

    u64 sharedBase;
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(sharedBase) : "l"(words));

    const u32 elementMask = mask / (SHARED_WIDTH / 4);
    u32 index = ((threadIdx.x / SHARED_GROUP) * ways) & elementMask;
    const u32 step = BLOCK_SIZE * ways + 1u;
#if SHARED_OP == 1
    u32 s0 = words[(4u * threadIdx.x) & mask];
    u32 s1 = words[(4u * threadIdx.x + 1u) & mask];
    u32 s2 = words[(4u * threadIdx.x + 2u) & mask];
    u32 s3 = words[(4u * threadIdx.x + 3u) & mask];
#else
    u32 accumulator = 0;
#endif
    BURST_TIMER_VARS();

    do
    {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
            const u64 address = sharedBase + static_cast<u64>(index) * static_cast<u64>(SHARED_WIDTH);
#if SHARED_OP == 1
#if SHARED_WIDTH == 16
            asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" : : "l"(address), "r"(s0), "r"(s1), "r"(s2), "r"(s3));
#elif SHARED_WIDTH == 8
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" : : "l"(address), "r"(s0), "r"(s1));
#else
            asm volatile("st.shared.u32 [%0], %1;" : : "l"(address), "r"(s0));
#endif
            ADVANCE_STORE_WORDS();
#else
#if SHARED_WIDTH == 16
            u32 x, y, z, w;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(address));
            accumulator ^= x ^ y ^ z ^ w;
#elif SHARED_WIDTH == 8
            u32 x, y;
            asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(x), "=r"(y) : "l"(address));
            accumulator ^= x ^ y;
#else
            u32 x;
            asm volatile("ld.shared.u32 %0, [%1];" : "=r"(x) : "l"(address));
            accumulator ^= x;
#endif
#endif
            index = (index + step) & elementMask;
        }

        iterations += UNROLL;
        now = globalTimer();
        IdleForDuty(idleRatio, burstIterations, burstStart, now);
    }
    while (now - start < durationNs);

#if SHARED_OP == 1
    PROBE_EPILOGUE(s0 ^ s1 ^ s2 ^ s3);
#else
    PROBE_EPILOGUE(accumulator);
#endif
}
