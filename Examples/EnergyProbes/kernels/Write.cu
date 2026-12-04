// Combined loads and stores: copy, in-place update, and local-memory spill traffic (probeWrite).

#ifndef WRITE_OP
#define WRITE_OP 0
#endif

#define LOCAL_FRAME_BYTES 1024
#define WRITE_GROUP 4

#if WIDTH == 16 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800 || (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100))
#define WRITE_GROUPS_ROLLED 1
#else
#define WRITE_GROUPS_ROLLED 0
#endif

#if WRITE_OP == 2 && FOOTPRINT / (WIDTH * BLOCK_SIZE * BLOCKS_PER_SM) * WIDTH > LOCAL_FRAME_BYTES
#error "WRITE_OP 2: FOOTPRINT / (BLOCK_SIZE x BLOCKS_PER_SM) must be at most LOCAL_FRAME_BYTES"
#endif

#if WIDTH == 16
#define LOAD_ELEMENT(op, address, v) asm volatile(op ".v4.u32 {%0,%1,%2,%3}, [%4];" \
    : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(address))
#define STORE_ELEMENT(op, address, v) asm volatile(op ".v4.u32 [%0], {%1,%2,%3,%4};" \
    : : "l"(address), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]))
#elif WIDTH == 8
#define LOAD_ELEMENT(op, address, v) asm volatile(op ".v2.u32 {%0,%1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "l"(address))
#define STORE_ELEMENT(op, address, v) asm volatile(op ".v2.u32 [%0], {%1,%2};" : : "l"(address), "r"(v[0]), "r"(v[1]))
#else
#define LOAD_ELEMENT(op, address, v) asm volatile(op ".u32 %0, [%1];" : "=r"(v[0]) : "l"(address))
#define STORE_ELEMENT(op, address, v) asm volatile(op ".u32 [%0], %1;" : : "l"(address), "r"(v[0]))
#endif

#if WRITE_OP == 2
#define LOAD_OP_NAME "ld.local"
#define STORE_OP_NAME "st.local"
#else
#define LOAD_OP_NAME "ld.global"
#define STORE_OP_NAME "st.global"
#endif

extern "C" __global__ void probeWrite(Element* __restrict__ data, u32* __restrict__ sink, u64* __restrict__ counts,
    u32* __restrict__ smCounters, const u32 gridSplit, const u32 activeSms, const u32 idleRatio, const u64 durationNs)
{
    PROBE_SLOT_PROLOGUE(activeSms);
    SEED_STORE_WORDS(data);

#if WRITE_OP == 2
    Element frame[LOCAL_FRAME_BYTES / WIDTH];
    const u64 frameBase = __cvta_generic_to_local(frame);
    const u32 mask = ThroughMemory(&sink[blockIdx.x * BLOCK_SIZE + threadIdx.x],
        static_cast<u32>(FOOTPRINT / (WIDTH * BLOCK_SIZE * BLOCKS_PER_SM)) - 1u);
    u32 index = 0;

    #pragma unroll 1
    for (u32 e = 0; e <= mask; ++e)
    {
        const u32 init[4] = {s0 ^ e, s1, s2, s3};
        const u64 address = frameBase + static_cast<u64>(e) * WIDTH;
        STORE_ELEMENT(STORE_OP_NAME, address, init);
    }
#else
    const u32 stripeBits = gridSplit != 0u ? Log2(GRID_STRIPES) : Log2(CeilPowerOfTwo(BLOCKS_PER_SM));
    const u32 stripeElements = Opaque(static_cast<u32>(static_cast<u64>(FOOTPRINT) / WIDTH)) >> stripeBits;
    const u32 stripe = gridSplit != 0u ? blockIdx.x : slot;
    Element* const stripeData = OpaquePointer(data + static_cast<u64>(stripe) * stripeElements);
#if WRITE_OP == 0
    const u32 mask = stripeElements / 2u - 1u;
    Element* const storeData = OpaquePointer(stripeData + stripeElements / 2u);
#else
    const u32 mask = stripeElements - 1u;
    Element* const storeData = stripeData;
#endif
    const u32 rows = (mask + 1u) / BLOCK_SIZE;
    const u32 rowBits = 31u - static_cast<u32>(__clz(rows));
    const u32 startRow = rowBits == 0 ? 0u : (blockIdx.x * 2654435769u) >> (32u - rowBits);
    u32 index = (startRow * BLOCK_SIZE + threadIdx.x) & mask;
#endif

    u32 accumulator = 0;
    BURST_TIMER_VARS();

    do
    {
#if WRITE_GROUPS_ROLLED
        #pragma unroll 1
#else
        #pragma unroll
#endif
        for (int g = 0; g < UNROLL / WRITE_GROUP; ++g)
        {
            u32 words[WRITE_GROUP][4];
            u32 offsets[WRITE_GROUP];

            #pragma unroll
            for (int u = 0; u < WRITE_GROUP; ++u)
            {
                offsets[u] = index;
#if WRITE_OP == 2
                const u64 address = frameBase + static_cast<u64>(index) * WIDTH;
                index = (index + 1u) & mask;
#else
                const Element* const address = stripeData + index;
                index = (index + BLOCK_SIZE) & mask;
#endif
                LOAD_ELEMENT(LOAD_OP_NAME, address, words[u]);
            }

            #pragma unroll
            for (int u = 0; u < WRITE_GROUP; ++u)
            {
#if WRITE_OP == 2
                const u64 address = frameBase + static_cast<u64>(offsets[u]) * WIDTH;
#else
                Element* const address = storeData + offsets[u];
#endif
                words[u][0] ^= s0;
#if WIDTH >= 8
                words[u][1] ^= s1;
#endif
#if WIDTH == 16
                words[u][2] ^= s2;
                words[u][3] ^= s3;
#endif
                STORE_ELEMENT(STORE_OP_NAME, address, words[u]);
                accumulator ^= words[u][0];
                ADVANCE_STORE_WORDS();
            }
        }

        iterations += (UNROLL / WRITE_GROUP) * WRITE_GROUP;
        now = globalTimer();
        IdleForDuty(idleRatio, burstIterations, burstStart, now);
    }
    while (now - start < durationNs);

    PROBE_EPILOGUE(accumulator ^ s0 ^ s1 ^ s2 ^ s3);
}
