// Global loads, stores, atomics, mixed compute/memory probes, L1 broadcast, and L1 bank-stride probes (probeGlobal).

#ifndef MIX_FFMA
#define MIX_FFMA 0
#endif
#ifndef MIX_L1
#define MIX_L1 0
#endif
#ifndef MIX_SHARED
#define MIX_SHARED 0
#endif
#define MIX_ANY (MIX_FFMA > 0 || MIX_L1 > 0 || MIX_SHARED > 0)
#ifndef GLOBAL_GROUP
#define GLOBAL_GROUP 1
#endif
#if GLOBAL_GROUP != 1 && (LOAD_OP != 0 || (GLOBAL_GROUP & (GLOBAL_GROUP - 1)) != 0 || GLOBAL_GROUP > 32)
#error "GLOBAL_GROUP is a power of two up to 32 and goes with LOAD_OP 0"
#endif
#if MIX_ANY && LOAD_OP != 0
#error "MIX_FFMA, MIX_L1 and MIX_SHARED go with LOAD_OP 0"
#endif
#ifndef LANE_STRIDE
#define LANE_STRIDE WIDTH
#endif
#if LANE_STRIDE != WIDTH && (LOAD_OP != 0 || LANE_STRIDE % WIDTH != 0 || LANE_STRIDE < WIDTH || GLOBAL_GROUP != 1 || MIX_ANY)
#error "LANE_STRIDE is a multiple of WIDTH and goes with LOAD_OP 0 alone"
#endif
#define LANE_ELEMENTS (LANE_STRIDE / WIDTH)
#if MIX_FFMA % 4 != 0
#error "MIX_FFMA must be a multiple of 4"
#endif
#if (LOAD_OP == 6 || LOAD_OP == 7) && WIDTH != 4
#error "The atomics (LOAD_OP 6 and 7) are 32-bit: WIDTH must be 4"
#endif

#define WRITES_WORDS (LOAD_OP == 5 || LOAD_OP == 6 || LOAD_OP == 7)
#define RETURNS_WORDS (LOAD_OP != 5 && LOAD_OP != 6)

extern "C" __global__ void probeGlobal(Element* __restrict__ data, u32* __restrict__ sink, u64* __restrict__ counts,
    u32* __restrict__ smCounters, const u32 gridSplit, const u32 activeSms, const u32 idleRatio, const u64 durationNs)
{
    PROBE_SLOT_PROLOGUE(activeSms);

    const u32 stripeBits = gridSplit != 0u ? Log2(GRID_STRIPES) : Log2(CeilPowerOfTwo(BLOCKS_PER_SM));
    const u32 stripeElements = Opaque(static_cast<u32>(static_cast<u64>(FOOTPRINT) / WIDTH)) >> stripeBits;
    const u32 stripe = gridSplit != 0u ? blockIdx.x : slot;
    Element* const stripeData = OpaquePointer(data + static_cast<u64>(stripe) * stripeElements);
    const u32 mask = stripeElements - 1u;

    const u32 rows = (mask + 1u) / BLOCK_SIZE;
    const u32 rowBits = 31u - static_cast<u32>(__clz(rows));
    const u32 startRow = rowBits == 0 ? 0u : (blockIdx.x * 2654435769u) >> (32u - rowBits);
#if GLOBAL_GROUP > 1
    u32 index = (startRow * BLOCK_SIZE + (threadIdx.x & ~(GLOBAL_GROUP - 1u))) & mask;
#elif LANE_STRIDE != WIDTH
    u32 index = (startRow * BLOCK_SIZE + threadIdx.x) * LANE_ELEMENTS & mask;
#else
    u32 index = (startRow * BLOCK_SIZE + threadIdx.x) & mask;
#endif

#if WRITES_WORDS
    SEED_STORE_WORDS(data);
#endif
#if RETURNS_WORDS
    u32 accumulator = 0;
#endif
#if MIX_ANY
    u32* const mixSlot = &sink[blockIdx.x * BLOCK_SIZE + threadIdx.x];
#endif
#if MIX_L1 > 0 || MIX_SHARED > 0
    const u32 mixStep = ThroughMemory(mixSlot, BLOCK_SIZE);
    const u32 mixMask = ThroughMemory(mixSlot, 2u * BLOCK_SIZE - 1u);
#endif
#if MIX_FFMA > 0
    const u32 mixInitial = 0x3f800000u | (mix((blockIdx.x * BLOCK_SIZE + threadIdx.x) * 16u) >> 10);
    float copies[4];
    float constants[4];
    for (int i = 0; i < 4; ++i)
    {
        copies[i] = __uint_as_float(ThroughMemory(mixSlot, mixInitial));
        constants[i] = __uint_as_float(ThroughMemory(mixSlot, 0xbff33333u));
    }
#endif
#if MIX_L1 > 0
    u32 l1Index = threadIdx.x;
#endif
#if MIX_SHARED > 0
    __shared__ uint4 mixShared[2 * BLOCK_SIZE];
    for (u32 i = threadIdx.x; i < 2 * BLOCK_SIZE; i += BLOCK_SIZE)
    {
        mixShared[i] = make_uint4(mix(4 * i), mix(4 * i + 1), mix(4 * i + 2), mix(4 * i + 3));
    }
    __syncthreads();
    const u32 sharedBase = static_cast<u32>(__cvta_generic_to_shared(mixShared));
    u32 sharedIndex = threadIdx.x;
#endif
    BURST_TIMER_VARS();

    do
    {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
            Element* const address = stripeData + index;
#if LOAD_OP == 5
            STORE();
#elif LOAD_OP == 6
            RED();
#elif LOAD_OP == 7
            WORD_VARIABLES;
            ATOM();
            accumulator ^= WORDS;
#else
            WORD_VARIABLES;
#if LOAD_OP == 0
            LOAD("ld.global");
#elif LOAD_OP == 1
            LOAD("ld.global.cg");
#elif LOAD_OP == 2
            NO_LOAD();
#elif LOAD_OP == 3
            LOAD("ld.global.ca");
#elif LOAD_OP == 4
            LOAD("ld.global.nc");
#else
#error "Unsupported LOAD_OP"
#endif
            accumulator ^= WORDS;
#endif
#if MIX_L1 > 0
            #pragma unroll
            for (int e = 0; e < MIX_L1; ++e)
            {
                Element* const address = stripeData + l1Index;
                WORD_VARIABLES;
                LOAD("ld.global");
                accumulator ^= WORDS;
                l1Index = (l1Index + mixStep) & mixMask;
            }
#endif
#if MIX_SHARED > 0
            #pragma unroll
            for (int e = 0; e < MIX_SHARED; ++e)
            {
                u32 sx, sy, sz, sw;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(sx), "=r"(sy), "=r"(sz), "=r"(sw)
                    : "r"(sharedBase + 16u * sharedIndex));
                accumulator ^= sx ^ sy ^ sz ^ sw;
                sharedIndex = (sharedIndex + mixStep) & mixMask;
            }
#endif
#if MIX_FFMA > 0
            #pragma unroll
            for (int f = 0; f < MIX_FFMA / 4; ++f)
            {
                const float a = copies[0], b = copies[1], c = copies[2], d = copies[3];
                copies[0] = fmaf(a, b, constants[0]);
                copies[1] = fmaf(c, d, constants[1]);
                copies[2] = fmaf(a, c, constants[2]);
                copies[3] = fmaf(b, d, constants[3]);
            }
#endif
#if WRITES_WORDS
            ADVANCE_STORE_WORDS();
#endif
#if LANE_STRIDE != WIDTH
            index = (index + BLOCK_SIZE * LANE_ELEMENTS + 1u) & mask;
#else
            index = (index + BLOCK_SIZE) & mask;
#endif
        }

        iterations += UNROLL;
        now = globalTimer();
        IdleForDuty(idleRatio, burstIterations, burstStart, now);
    }
    while (now - start < durationNs);

#if WRITES_WORDS && RETURNS_WORDS
    PROBE_EPILOGUE(accumulator ^ s0 ^ s1 ^ s2 ^ s3);
#elif WRITES_WORDS
    PROBE_EPILOGUE(s0 ^ s1 ^ s2 ^ s3);
#elif MIX_FFMA > 0
    PROBE_EPILOGUE(accumulator ^ __float_as_uint(copies[0]) ^ __float_as_uint(copies[1])
        ^ __float_as_uint(copies[2]) ^ __float_as_uint(copies[3]));
#else
    PROBE_EPILOGUE(accumulator);
#endif
}
