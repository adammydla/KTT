// Common header prepended to every probe kernel file by KernelSource (ProbeKernels.cpp).
// Note: Access loops and recurrences use token-preserving preprocessor macros rather than C++ helper structs so that
// ptxas register allocation and SASS instruction scheduling remain 100% identical (verified by tools/check_sass.py --against).

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif
#ifndef UNROLL
#define UNROLL 16
#endif
#ifndef BLOCKS_PER_SM
#define BLOCKS_PER_SM 4
#endif
#ifndef BURST_ACCESSES
#define BURST_ACCESSES 64
#endif
#ifndef LOAD_OP
#define LOAD_OP 0
#endif
#ifndef WIDTH
#define WIDTH 16
#endif
#ifndef FOOTPRINT
#define FOOTPRINT 32768
#endif
#ifndef GRID_STRIPES
#define GRID_STRIPES 1024
#endif

static_assert(BURST_ACCESSES % UNROLL == 0 && BURST_ACCESSES > 0, "BURST_ACCESSES must be a positive multiple of UNROLL");

#define SM_COUNTER_ENTRIES 1024
#define DUTY_PERIOD_NS (1u << 19)

typedef unsigned int u32;
typedef unsigned long long u64;

#if WIDTH == 16
typedef uint4 Element;
#elif WIDTH == 8
typedef uint2 Element;
#elif WIDTH == 4
typedef u32 Element;
#else
#error "Unsupported WIDTH"
#endif

__device__ __forceinline__ u64 globalTimer()
{
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ u32 SmId()
{
    u32 id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
}

__host__ __device__ constexpr u32 CeilPowerOfTwo(const u32 value)
{
    u32 result = 1;
    while (result < value)
    {
        result *= 2;
    }
    return result;
}

__host__ __device__ constexpr u32 Log2(const u32 powerOfTwo)
{
    u32 result = 0;
    while ((1u << result) < powerOfTwo)
    {
        ++result;
    }
    return result;
}

__device__ __forceinline__ u32 Opaque(u32 value)
{
    asm volatile("" : "+r"(value));
    return value;
}

template <typename T>
__device__ __forceinline__ T* OpaquePointer(T* pointer)
{
    asm volatile("" : "+l"(pointer));
    return pointer;
}

// Stores `value` to `slot` and loads it back (both volatile) so ptxas cannot fold or merge equal register copies.
__device__ __forceinline__ u32 ThroughMemory(u32* slot, const u32 value)
{
    u32 result;
    asm volatile("st.volatile.global.u32 [%1], %2;\n\tld.volatile.global.u32 %0, [%1];"
        : "=r"(result) : "l"(slot), "r"(value) : "memory");
    return result;
}

__device__ __forceinline__ u32 mix(u32 x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ void IdleForDuty(const u32 idleRatio, u32& burstIterations, u64& burstStart, u64& now)
{
    if (--burstIterations != 0)
    {
        return;
    }

    burstIterations = BURST_ACCESSES / UNROLL;
    const u64 sleepNs = ((now - burstStart) * idleRatio) >> 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" : : "r"(static_cast<u32>(sleepNs < 1000000ull ? sleepNs : 1000000ull)));
    now = globalTimer();
#else
    const u64 wakeUp = now + sleepNs;
    while (now < wakeUp)
    {
        now = globalTimer();
    }
#endif
    burstStart = now;
}

__device__ __forceinline__ void IdleForDutyWindow(const u32 activeNs, u64& now)
{
    u32 phase = static_cast<u32>(now) & (DUTY_PERIOD_NS - 1u);
    while (phase >= activeNs)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("nanosleep.u32 %0;" : : "r"(DUTY_PERIOD_NS - phase));
#endif
        now = globalTimer();
        phase = static_cast<u32>(now) & (DUTY_PERIOD_NS - 1u);
    }
}

__device__ __forceinline__ void countLaunch(u64* counts)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        atomicAdd(&counts[3 * gridDim.x], 1ull);
    }
}

__device__ __forceinline__ bool smActive(const u32 activeSms)
{
    return SmId() < activeSms;
}

__device__ __forceinline__ void writeBlockStats(u64* blockCount, u64* counts, const u64 iterations, const u64 activeNs)
{
    atomicAdd(blockCount, iterations);
    __syncthreads();
    if (threadIdx.x == 0)
    {
        atomicAdd(&counts[blockIdx.x], *blockCount);
        atomicAdd(&counts[gridDim.x + blockIdx.x], activeNs);
    }
}

__device__ __forceinline__ u32 claimSlot(u32* smCounters, u64* counts)
{
    const u32 sm = SmId();
    const u32 slot = atomicAdd(&smCounters[sm % SM_COUNTER_ENTRIES], 1u) % BLOCKS_PER_SM;
    counts[2 * gridDim.x + blockIdx.x] = (static_cast<u64>(sm) << 32) | slot;
    return slot;
}

// Token-equivalent kernel prologues, epilogues, and GF(2) store-word recurrences shared across probe files.
#define PROBE_PROLOGUE(activeSms) \
    __shared__ u64 blockCount; \
    countLaunch(counts); \
    if (!smActive(activeSms)) { return; } \
    if (threadIdx.x == 0) { blockCount = 0; } \
    __syncthreads()

#define PROBE_SLOT_PROLOGUE(activeSms) \
    __shared__ u64 blockCount; \
    __shared__ u32 slot; \
    countLaunch(counts); \
    if (threadIdx.x == 0) { blockCount = 0; slot = claimSlot(smCounters, counts); } \
    __syncthreads(); \
    if (!smActive(activeSms)) { return; }

#define PROBE_EPILOGUE(val) \
    writeBlockStats(&blockCount, counts, iterations, now - start); \
    sink[blockIdx.x * BLOCK_SIZE + threadIdx.x] = (val)

#define BURST_TIMER_VARS() \
    u64 iterations = 0; \
    const u64 start = globalTimer(); \
    u64 now = start; \
    u64 burstStart = start; \
    u32 burstIterations = BURST_ACCESSES / UNROLL

#define SEED_STORE_WORDS(ptr) \
    const uint4 seed = reinterpret_cast<const uint4*>(ptr)[blockIdx.x * BLOCK_SIZE + threadIdx.x]; \
    u32 s0 = seed.x; u32 s1 = seed.y; u32 s2 = seed.z; u32 s3 = seed.w

#define ADVANCE_STORE_WORDS() \
    const u32 next = s0 ^ s1; s0 = s1; s1 = s2; s2 = s3; s3 = next

#if WIDTH == 16
#define WORD_VARIABLES u32 x, y, z, w
#define LOAD(op) asm volatile(op ".v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(address))
#define NO_LOAD() asm volatile("mov.b64 {%0,%1}, %4;\n\tmov.b64 {%2,%3}, %4;" \
    : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(address))
#define STORE() asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" : : "l"(address), "r"(s0), "r"(s1), "r"(s2), "r"(s3))
#define WORDS (x ^ y ^ z ^ w)
#elif WIDTH == 8
#define WORD_VARIABLES u32 x, y
#define LOAD(op) asm volatile(op ".v2.u32 {%0,%1}, [%2];" : "=r"(x), "=r"(y) : "l"(address))
#define NO_LOAD() asm volatile("mov.b64 {%0,%1}, %2;" : "=r"(x), "=r"(y) : "l"(address))
#define STORE() asm volatile("st.global.v2.u32 [%0], {%1,%2};" : : "l"(address), "r"(s0), "r"(s1))
#define WORDS (x ^ y)
#else
#define WORD_VARIABLES u32 x
#define LOAD(op) asm volatile(op ".u32 %0, [%1];" : "=r"(x) : "l"(address))
#define NO_LOAD() asm volatile("{\n\t.reg .b32 high;\n\tmov.b64 {%0,high}, %1;\n\t}" : "=r"(x) : "l"(address))
#define STORE() asm volatile("st.global.u32 [%0], %1;" : : "l"(address), "r"(s0))
#define RED() asm volatile("red.global.add.u32 [%0], %1;" : : "l"(address), "r"(s0))
#define ATOM() asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(x) : "l"(address), "r"(s0))
#define WORDS (x)
#endif
