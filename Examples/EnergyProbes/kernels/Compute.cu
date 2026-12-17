// Arithmetic, tensor-core, warp/barrier, partial-lane, single-opcode, and operand-reuse probes (probeCompute).

#ifndef COMPUTE_OP
#define COMPUTE_OP 1
#endif
#ifndef COMPUTE_LANES
#define COMPUTE_LANES 32
#endif
#if COMPUTE_LANES < 1 || COMPUTE_LANES > 32
#error "COMPUTE_LANES must be 1-32"
#endif

#ifndef COMPUTE_OPCODE
#define COMPUTE_OPCODE 1
#endif
#ifndef COMPUTE_CONSTANT
#define COMPUTE_CONSTANT 0
#endif

#define OPCODE_OPERANDS 16
#define OPCODE_FLOAT (COMPUTE_OPCODE <= 3)
#define OPCODE_DOUBLE (COMPUTE_OPCODE >= 4 && COMPUTE_OPCODE <= 6)
#define OPCODE_INTEGER (COMPUTE_OPCODE >= 7 && COMPUTE_OPCODE <= 9)
#define OPCODE_MUFU (COMPUTE_OPCODE >= 10 && COMPUTE_OPCODE <= 15)
#define OPCODE_REUSE (COMPUTE_OPCODE >= 20 && COMPUTE_OPCODE <= 22)
#define OPCODE_SIMPLE (COMPUTE_OPCODE >= 23 && COMPUTE_OPCODE <= 28)
#define OPCODE_SIMPLE_FLOAT (COMPUTE_OPCODE == 24 || COMPUTE_OPCODE == 26)

#if COMPUTE_OP == 5
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define HMMA_A 4
#define HMMA_B 2
#define HMMA_D 4
#elif __CUDA_ARCH__ >= 750
#define HMMA_A 2
#define HMMA_B 1
#define HMMA_D 4
#elif __CUDA_ARCH__ >= 700
#define HMMA_A 2
#define HMMA_B 2
#define HMMA_D 8
#else
#error "COMPUTE_OP 5 (HMMA) needs sm_70 or newer"
#endif
#endif

#if COMPUTE_OP >= 13 && COMPUTE_OP <= 15 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "COMPUTE_OP 13-15 (IMMA, DMMA, sparse HMMA) need sm_80 or newer"
#endif
#if COMPUTE_OP == 16 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
#error "COMPUTE_OP 16 (FP8 mma.sync) needs sm_89 or newer"
#endif

#define SPARSE_METADATA 0x44444444u
#define COMPUTE_CHAINS 4
#define INDEXED_VALUES 32
#define INDEXED_UNROLL 4

#define SEED_CHAOTIC_F32(arr, n) \
    for (int i = 0; i < (n); ++i) { (arr)[i] = __uint_as_float((0x3f800000u | (mix(seed + i) >> 10)) & payloadMask); }

#define SEED_LCG_U32(arr, n) \
    for (int i = 0; i < (n); ++i) { (arr)[i] = mix(seed + i) & payloadMask; }

#define REDUCE_XOR(n, expr) \
    for (int i = 0; i < (n); ++i) { result ^= (expr); }

#define MUFU_ASM(op, arg) asm(op " %0, %1;" : "=f"(result) : "f"(arg))

extern "C" __global__ void probeCompute(u32* __restrict__ sink, u64* __restrict__ counts, const u32 activeSms,
    const u32 idleRatio, const u32 payloadMask, const u32 operandA, const u32 operandC, const u64 durationNs)
{
    PROBE_PROLOGUE(activeSms);
    const u32 seed = (blockIdx.x * BLOCK_SIZE + threadIdx.x) * 16u;

#if COMPUTE_OP == 1 || COMPUTE_OP == 12
    float value[COMPUTE_CHAINS];
    const float c = __uint_as_float(operandC);
    SEED_CHAOTIC_F32(value, COMPUTE_CHAINS);
#elif COMPUTE_OP == 2
    double value[COMPUTE_CHAINS];
    const double c = static_cast<double>(__uint_as_float(operandC));
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        value[i] = static_cast<double>(__uint_as_float((0x3f800000u | (mix(seed + i) >> 10)) & payloadMask));
    }
#elif COMPUTE_OP == 3
    u32 value[COMPUTE_CHAINS];
    const u32 a = operandA;
    const u32 c = operandC;
    SEED_LCG_U32(value, COMPUTE_CHAINS);
#elif COMPUTE_OP == 4
    u32 value[COMPUTE_CHAINS];
    const u32 c = operandC;
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        value[i] = (0x3c003c00u | (mix(seed + i) & 0x01ff01ffu)) & payloadMask;
    }
#elif COMPUTE_OP == 6
    float value[COMPUTE_CHAINS];
    const float a = __uint_as_float(operandA);
    const float c = __uint_as_float(operandC);
    SEED_CHAOTIC_F32(value, COMPUTE_CHAINS);
#elif COMPUTE_OP == 5
    u32 a[2][HMMA_A];
    u32 b[2][HMMA_B];
    float d[COMPUTE_CHAINS][HMMA_D];
    for (int s = 0; s < 2; ++s)
    {
        for (int j = 0; j < HMMA_A; ++j) { a[s][j] = (0x3c003c00u | (mix(seed + 8 * s + j) & 0x83ff83ffu)) & payloadMask; }
        for (int j = 0; j < HMMA_B; ++j) { b[s][j] = (0x3c003c00u | (mix(seed + 8 * s + 4 + j) & 0x83ff83ffu)) & payloadMask; }
    }
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        for (int j = 0; j < HMMA_D; ++j) { d[i][j] = 0.0f; }
    }
#elif COMPUTE_OP == 13 || COMPUTE_OP == 15 || COMPUTE_OP == 16
#if COMPUTE_OP == 15
#define TENSOR_B 4
    const u32 base = 0x3c003c00u, random = 0x83ff83ffu;
#elif COMPUTE_OP == 16
#define TENSOR_B 2
    const u32 base = 0x30303030u, random = 0x87878787u;
#else
#define TENSOR_B 2
    const u32 base = 0u, random = 0xffffffffu;
#endif
    u32 a[2][4];
    u32 b[2][TENSOR_B];
#if COMPUTE_OP == 13
    int d[COMPUTE_CHAINS][4];
#else
    float d[COMPUTE_CHAINS][4];
#endif
    for (int s = 0; s < 2; ++s)
    {
        for (int j = 0; j < 4; ++j) { a[s][j] = (base | (mix(seed + 8 * s + j) & random)) & payloadMask; }
        for (int j = 0; j < TENSOR_B; ++j) { b[s][j] = (base | (mix(seed + 8 * s + 4 + j) & random)) & payloadMask; }
    }
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        for (int j = 0; j < 4; ++j) { d[i][j] = 0; }
    }
#elif COMPUTE_OP == 14
    double a[2], b[2], d[COMPUTE_CHAINS][2];
    const unsigned long long payloadMask64 = (static_cast<unsigned long long>(payloadMask) << 32) | payloadMask;
    for (int s = 0; s < 2; ++s)
    {
        const unsigned long long ha = 0x3ff00000u | (mix(seed + 4 * s) & 0x800fffffu);
        const unsigned long long hb = 0x3ff00000u | (mix(seed + 4 * s + 2) & 0x800fffffu);
        a[s] = __longlong_as_double(static_cast<long long>(((ha << 32) | mix(seed + 4 * s + 1)) & payloadMask64));
        b[s] = __longlong_as_double(static_cast<long long>(((hb << 32) | mix(seed + 4 * s + 3)) & payloadMask64));
    }
    for (int i = 0; i < COMPUTE_CHAINS; ++i) { d[i][0] = 0.0; d[i][1] = 0.0; }
#elif COMPUTE_OP == 9
    static_assert(COMPUTE_CHAINS == 4, "COMPUTE_OP 9 updates four copies of one chain");
    u32* const slot = &sink[blockIdx.x * BLOCK_SIZE + threadIdx.x];
    const u32 initial = (0x3f800000u | (mix(seed) >> 10)) & payloadMask;
    float copies[COMPUTE_CHAINS], constants[COMPUTE_CHAINS];
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        copies[i] = __uint_as_float(ThroughMemory(slot, initial));
        constants[i] = __uint_as_float(ThroughMemory(slot, operandC));
    }
#elif COMPUTE_OP == 10
    u32 value[COMPUTE_CHAINS];
    SEED_LCG_U32(value, COMPUTE_CHAINS);
#elif COMPUTE_OP == 11
#elif COMPUTE_OP == 8
    float value[INDEXED_VALUES];
    const float c = __uint_as_float(operandC);
    SEED_CHAOTIC_F32(value, INDEXED_VALUES);
#elif COMPUTE_OP == 17
#if COMPUTE_OPCODE < 1 || COMPUTE_OPCODE > 28
#error "COMPUTE_OPCODE must be 1-28"
#endif
#if OPCODE_FLOAT || OPCODE_MUFU || COMPUTE_OPCODE == 17 || COMPUTE_OPCODE == 19 || OPCODE_REUSE || OPCODE_SIMPLE_FLOAT
    float value[COMPUTE_CHAINS];
    const float c = __uint_as_float(operandC);
#elif OPCODE_DOUBLE
    double value[COMPUTE_CHAINS];
#else
    u32 value[COMPUTE_CHAINS];
#if !OPCODE_SIMPLE
    const u32 a = operandA;
#endif
#endif
#if OPCODE_FLOAT || OPCODE_DOUBLE
#if OPCODE_FLOAT
    typedef float Real;
#else
    typedef double Real;
#endif
    Real addend[OPCODE_OPERANDS], factor[OPCODE_OPERANDS];
    for (int k = 0; k < OPCODE_OPERANDS / 2; ++k)
    {
        const u32 bits = mix(seed + 64 + k) & payloadMask;
#if COMPUTE_CONSTANT
        addend[k] = static_cast<Real>(0.3f);
        factor[k] = static_cast<Real>(1.25f);
#else
        addend[k] = static_cast<Real>(__uint_as_float(0x3f800000u | (bits >> 9)) - 1.5f);
        factor[k] = static_cast<Real>(__uint_as_float(0x3f800000u | (mix(bits) >> 9)));
#endif
        addend[k + OPCODE_OPERANDS / 2] = -addend[k];
        factor[k + OPCODE_OPERANDS / 2] = static_cast<Real>(1) / factor[k];
    }
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        value[i] = static_cast<Real>(__uint_as_float((0x3f800000u | (mix(seed + i) >> 10)) & payloadMask));
    }
#elif OPCODE_REUSE
    u32* const slot = &sink[blockIdx.x * BLOCK_SIZE + threadIdx.x];
    float baseFactor[4], baseAddend[4];
    for (int k = 0; k < 2; ++k)
    {
        const u32 bits = mix(seed + 64 + k) & payloadMask;
        baseAddend[k] = __uint_as_float(0x3f800000u | (bits >> 9)) - 1.5f;
        baseFactor[k] = __uint_as_float(0x3f800000u | (mix(bits) >> 9));
        baseAddend[k + 2] = -baseAddend[k];
        baseFactor[k + 2] = 1.0f / baseFactor[k];
    }
    float factor[COMPUTE_CHAINS][4], addend[COMPUTE_CHAINS][4];
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            factor[i][j] = __uint_as_float(ThroughMemory(slot, __float_as_uint(baseFactor[j])));
            addend[i][j] = __uint_as_float(ThroughMemory(slot, __float_as_uint(baseAddend[j])));
        }
        value[i] = __uint_as_float((0x3f800000u | (mix(seed + i) >> 10)) & payloadMask);
    }
#elif OPCODE_SIMPLE
    // below[k] < above[j] for all k and j: minima and maxima take turns, so every one of them changes the value to another operand;
    // the compares see values on both sides of theirs
#if OPCODE_SIMPLE_FLOAT
    float below[OPCODE_OPERANDS], above[OPCODE_OPERANDS];
#else
    u32 below[OPCODE_OPERANDS], above[OPCODE_OPERANDS];
#endif
    for (int k = 0; k < OPCODE_OPERANDS; ++k)
    {
        const u32 bits = mix(seed + 64 + k) & payloadMask;
#if OPCODE_SIMPLE_FLOAT
        below[k] = -__uint_as_float(0x3f800000u | (bits >> 9));
        above[k] = __uint_as_float(0x3f800000u | (mix(bits) >> 9));
#else
        below[k] = bits >> 1;
        above[k] = mix(bits) | 0x80000000u;
#endif
    }
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        value[i] = above[i];
    }
#elif OPCODE_INTEGER
    u32 operand[OPCODE_OPERANDS];
    for (int k = 0; k < OPCODE_OPERANDS; ++k)
    {
#if COMPUTE_CONSTANT
        operand[k] = 0x9e3779b9u & payloadMask;
#else
        operand[k] = mix(seed + 64 + k) & payloadMask;
#endif
    }
    SEED_LCG_U32(value, COMPUTE_CHAINS);
#else
    u32 folded[COMPUTE_CHAINS];
    for (int i = 0; i < COMPUTE_CHAINS; ++i)
    {
        folded[i] = 0;
#if COMPUTE_OPCODE == 16 || COMPUTE_OPCODE == 18
        value[i] = mix(seed + i) & payloadMask;
#else
        value[i] = __uint_as_float((0x3f800000u | (mix(seed + i) >> 10)) & payloadMask);
#endif
    }
#endif
#elif COMPUTE_OP != 0
#error "Unsupported COMPUTE_OP"
#endif

#if COMPUTE_OP == 11
#define COMPUTE_MORE(now) (__syncthreads_or((now) - start < durationNs) != 0)
#else
#define COMPUTE_MORE(now) ((now) - start < durationNs)
#endif

    const u32 activeNs = static_cast<u32>((static_cast<u64>(DUTY_PERIOD_NS) << 16) / (65536u + idleRatio));
    u64 iterations = 0;
    const u64 start = globalTimer();
    u64 now = start;

    do
    {
#if COMPUTE_OP == 8
        #pragma unroll INDEXED_UNROLL
        for (int j = 0; j < INDEXED_VALUES; ++j)
        {
            value[j] = fmaf(value[j], value[j], c);
        }
#elif COMPUTE_OP == 12
        #pragma unroll 1
        for (int u = 0; u < UNROLL; ++u)
        {
            #pragma unroll
            for (int i = 0; i < COMPUTE_CHAINS; ++i)
            {
                value[i] = fmaf(value[i], value[i], c);
            }
        }
#else
#if COMPUTE_LANES < 32
        if ((threadIdx.x & 31u) < COMPUTE_LANES)
        {
#endif
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
            #pragma unroll
            for (int i = 0; i < COMPUTE_CHAINS; ++i)
            {
#if COMPUTE_OP == 1
                value[i] = fmaf(value[i], value[i], c);
#elif COMPUTE_OP == 2
                value[i] = fma(value[i], value[i], c);
#elif COMPUTE_OP == 3
                value[i] = value[i] * a + c;
#elif COMPUTE_OP == 4
                asm("fma.rn.f16x2 %0, %0, %0, %1;" : "+r"(value[i]) : "r"(c));
#elif COMPUTE_OP == 5
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                    : "r"(a[i % 2][0]), "r"(a[i % 2][1]), "r"(a[i % 2][2]), "r"(a[i % 2][3]), "r"(b[i % 2][0]), "r"(b[i % 2][1]));
#elif __CUDA_ARCH__ >= 750
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                    : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                    : "r"(a[i % 2][0]), "r"(a[i % 2][1]), "r"(b[i % 2][0]));
#else
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                    : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3]), "+f"(d[i][4]), "+f"(d[i][5]), "+f"(d[i][6]), "+f"(d[i][7])
                    : "r"(a[i % 2][0]), "r"(a[i % 2][1]), "r"(b[i % 2][0]), "r"(b[i % 2][1]));
#endif
#elif COMPUTE_OP == 13
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(d[i][0]), "+r"(d[i][1]), "+r"(d[i][2]), "+r"(d[i][3])
                    : "r"(a[i % 2][0]), "r"(a[i % 2][1]), "r"(a[i % 2][2]), "r"(a[i % 2][3]), "r"(b[i % 2][0]), "r"(b[i % 2][1]));
#elif COMPUTE_OP == 14
                asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+d"(d[i][0]), "+d"(d[i][1]) : "d"(a[i % 2]), "d"(b[i % 2]));
#elif COMPUTE_OP == 15
                asm volatile("mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;"
                    : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                    : "r"(a[i % 2][0]), "r"(a[i % 2][1]), "r"(a[i % 2][2]), "r"(a[i % 2][3]),
                      "r"(b[i % 2][0]), "r"(b[i % 2][1]), "r"(b[i % 2][2]), "r"(b[i % 2][3]), "r"(SPARSE_METADATA));
#elif COMPUTE_OP == 16
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
                    : "r"(a[i % 2][0]), "r"(a[i % 2][1]), "r"(a[i % 2][2]), "r"(a[i % 2][3]), "r"(b[i % 2][0]), "r"(b[i % 2][1]));
#elif COMPUTE_OP == 6
                float root;
                asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(fabsf(value[i])));
                value[i] = fmaf(root, a, c);
#elif COMPUTE_OP == 10
                asm volatile("shfl.sync.bfly.b32 %0, %0, %1, 0x1f, 0xffffffff;" : "+r"(value[i]) : "r"(1u << i));
#elif COMPUTE_OP == 11
                asm volatile("bar.sync 0;" ::: "memory");
#elif COMPUTE_OP == 17
                {
                    const int k = (u * COMPUTE_CHAINS + i) % OPCODE_OPERANDS;
#if COMPUTE_OPCODE == 1 || COMPUTE_OPCODE == 4
                    value[i] = value[i] + addend[k];
#elif COMPUTE_OPCODE == 2 || COMPUTE_OPCODE == 5
                    value[i] = value[i] * factor[k];
#elif COMPUTE_OPCODE == 3 || COMPUTE_OPCODE == 6
                    value[i] = fma(value[i], factor[k], addend[k]);
#elif COMPUTE_OPCODE == 7
                    value[i] = Opaque(value[i] + operand[k]);  // CUDA 13.3 adds a chain's operands once, outside the loop, if it can
#elif COMPUTE_OPCODE == 8
                    value[i] ^= operand[k];
#elif COMPUTE_OPCODE == 9
                    value[i] = __funnelshift_l(operand[k], value[i], 13);
#elif COMPUTE_OPCODE == 16
                    value[i] = value[i] * a + 1013904223u;
                    folded[i] ^= __float_as_uint(__int2float_rn(static_cast<int>(value[i])));
#elif COMPUTE_OPCODE == 17
                    value[i] = fmaf(value[i], value[i], c);
                    folded[i] ^= static_cast<u32>(__float2int_rn(value[i] * 1048576.0f));
#elif COMPUTE_OPCODE == 18
                    value[i] = value[i] * a + 1013904223u;
                    folded[i] += __popc(value[i]);
#elif COMPUTE_OPCODE == 20
                    value[i] = fmaf(value[i], factor[i][k / 4], addend[i][k / 4]);
#elif COMPUTE_OPCODE == 21
                    value[i] = fmaf(value[i], factor[0][k / 4], addend[i][k / 4]);
#elif COMPUTE_OPCODE == 22
                    value[i] = fmaf(value[i], factor[0][k / 4], addend[0][k / 4]);
#elif COMPUTE_OPCODE == 23
                    value[i] = u % 2 == 0 ? min(value[i], below[k]) : max(value[i], above[k]);
#elif COMPUTE_OPCODE == 24
                    value[i] = u % 2 == 0 ? fminf(value[i], below[k]) : fmaxf(value[i], above[k]);
#elif COMPUTE_OPCODE == 25 || COMPUTE_OPCODE == 26
                    value[i] = value[i] < (k % 2 == 0 ? below[k] : above[k]) ? above[(k + 5) % OPCODE_OPERANDS]
                        : below[(k + 11) % OPCODE_OPERANDS];
#elif COMPUTE_OPCODE == 27
                    value[i] = Opaque(Opaque(value[i] + below[k]) + above[k]);
#elif COMPUTE_OPCODE == 28
                    value[i] = u % 2 == 0 ? value[i] + below[k] : value[i] ^ above[k];  // in turns, so that they cannot be merged
#elif COMPUTE_OPCODE == 19
                    value[i] = fmaf(value[i], value[i], c);
                    {
                        const double wide = static_cast<double>(value[i]);
                        folded[i] ^= __float_as_uint(static_cast<float>(wide * 0.1));
                    }
#else
                    value[i] = fmaf(value[i], value[i], c);
                    float result;
#if COMPUTE_OPCODE == 10
                    MUFU_ASM("ex2.approx.ftz.f32", value[i]);
#elif COMPUTE_OPCODE == 11
                    MUFU_ASM("lg2.approx.ftz.f32", fabsf(value[i]));
#elif COMPUTE_OPCODE == 12
                    MUFU_ASM("sin.approx.ftz.f32", value[i]);
#elif COMPUTE_OPCODE == 13
                    MUFU_ASM("rcp.approx.ftz.f32", value[i]);
#elif COMPUTE_OPCODE == 14
                    MUFU_ASM("sqrt.approx.ftz.f32", fabsf(value[i]));
#else
                    MUFU_ASM("tanh.approx.f32", value[i]);
#endif
                    folded[i] ^= __float_as_uint(result);
#endif
                }
#elif COMPUTE_OP == 9
                if (i == 0)
                {
                    const float a = copies[0], b = copies[1], c = copies[2], d = copies[3];
                    copies[0] = fmaf(a, b, constants[0]);
                    copies[1] = fmaf(c, d, constants[1]);
                    copies[2] = fmaf(a, c, constants[2]);
                    copies[3] = fmaf(b, d, constants[3]);
                }
#endif
            }
        }
#if COMPUTE_LANES < 32
        }
#endif
#endif

#if COMPUTE_OP == 8
        iterations += INDEXED_VALUES;
#elif COMPUTE_LANES < 32
        iterations += (threadIdx.x & 31u) < COMPUTE_LANES ? UNROLL * COMPUTE_CHAINS : 0;
#else
        iterations += UNROLL * COMPUTE_CHAINS;
#endif
        now = globalTimer();
        IdleForDutyWindow(activeNs, now);
    }
    while (COMPUTE_MORE(now));

    u32 result = 0;
#if COMPUTE_OP == 1 || COMPUTE_OP == 6 || COMPUTE_OP == 12
    REDUCE_XOR(COMPUTE_CHAINS, __float_as_uint(value[i]));
#elif COMPUTE_OP == 2
    REDUCE_XOR(COMPUTE_CHAINS, static_cast<u32>(__double_as_longlong(value[i])));
#elif COMPUTE_OP == 3 || COMPUTE_OP == 4 || COMPUTE_OP == 10
    REDUCE_XOR(COMPUTE_CHAINS, value[i]);
#elif COMPUTE_OP == 5
    for (int i = 0; i < COMPUTE_CHAINS; ++i) { for (int j = 0; j < HMMA_D; ++j) { result ^= __float_as_uint(d[i][j]); } }
#elif COMPUTE_OP == 8
    REDUCE_XOR(INDEXED_VALUES, __float_as_uint(value[i]));
#elif COMPUTE_OP == 13
    for (int i = 0; i < COMPUTE_CHAINS; ++i) { for (int j = 0; j < 4; ++j) { result ^= static_cast<u32>(d[i][j]); } }
#elif COMPUTE_OP == 15 || COMPUTE_OP == 16
    for (int i = 0; i < COMPUTE_CHAINS; ++i) { for (int j = 0; j < 4; ++j) { result ^= __float_as_uint(d[i][j]); } }
#elif COMPUTE_OP == 14
    REDUCE_XOR(COMPUTE_CHAINS, static_cast<u32>(__double_as_longlong(d[i][0]) ^ __double_as_longlong(d[i][1])));
#elif COMPUTE_OP == 9
    REDUCE_XOR(COMPUTE_CHAINS, __float_as_uint(copies[i]));
#elif COMPUTE_OP == 17
#if OPCODE_FLOAT || OPCODE_REUSE || OPCODE_SIMPLE_FLOAT
    REDUCE_XOR(COMPUTE_CHAINS, __float_as_uint(value[i]));
#elif OPCODE_DOUBLE
    REDUCE_XOR(COMPUTE_CHAINS, static_cast<u32>(__double_as_longlong(value[i])));
#elif OPCODE_INTEGER || OPCODE_SIMPLE
    REDUCE_XOR(COMPUTE_CHAINS, value[i]);
#else
    REDUCE_XOR(COMPUTE_CHAINS, folded[i]);
#endif
#endif

    PROBE_EPILOGUE(result);
}
