// The advice test (2026-12-04): two PolyBench kernels of HeldOut3.cu rewritten the way tools/energy_diagnose.py advises,
// to check that the problems it names are real and what fixing them saves. Same computations and data as there.
//   gesummv_warp  "scattered loads" / "row walks": a warp per row, the lanes read neighbouring words (HeldOut3: a
//                 thread per row, every lane in a line of its own)
//   syrk_tiled    "scattered loads": TILE x TILE tiles of A staged through shared memory with coalesced loads (HeldOut3:
//                 lane j reads row j of A); PAD = 0 leaves the tile's column reads with bank conflicts, PAD = 1 pads them

// NVRTC compiles the whole file for either kernel, so each one's parameters need a value when the other is tuned.
#ifndef UNROLL
#define UNROLL 1
#endif
#ifndef BLOCK_X
#define BLOCK_X 256
#endif
#ifndef TILE
#define TILE 16
#endif
#ifndef PAD
#define PAD 1
#endif
#define PRAGMA(x) _Pragma(#x)
#define UNROLL_LOOP_N(n) PRAGMA(unroll n)
#define UNROLL_LOOP UNROLL_LOOP_N(UNROLL)

// y = alpha * A x + beta * B x; BLOCK_X threads per block, one row per warp.
extern "C" __global__ void gesummv_warp(const int n, const float alpha, const float beta, const float* A, const float* B,
    float* tmp, const float* x, float* y)
{
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * (BLOCK_X / 32) + (threadIdx.x >> 5);
    if (i >= n)
    {
        return;
    }
    float t = 0.0f;
    float s = 0.0f;
    UNROLL_LOOP
    for (int j = lane; j < n; j += 32)
    {
        const float xj = x[j];
        t += A[i * n + j] * xj;
        s += B[i * n + j] * xj;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        t += __shfl_down_sync(0xffffffffu, t, offset);
        s += __shfl_down_sync(0xffffffffu, s, offset);
    }
    if (lane == 0)
    {
        tmp[i] = t;
        y[i] = alpha * t + beta * s;
    }
}

// C = alpha * A A^T + beta * C with TILE x TILE blocks; thread (x, y) computes C[i0 + y][j0 + x].
extern "C" __global__ void syrk_tiled(const int ni, const int nj, const float alpha, const float beta, const float* a, float* c)
{
    __shared__ float rows[TILE][TILE];
    __shared__ float cols[TILE][TILE + PAD];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int i = blockIdx.y * TILE + ty;
    const int j = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int k0 = 0; k0 < nj; k0 += TILE)
    {
        // both tiles read along k: neighbouring lanes, neighbouring words
        rows[ty][tx] = a[(blockIdx.y * TILE + ty) * nj + k0 + tx];
        cols[ty][tx] = a[(blockIdx.x * TILE + ty) * nj + k0 + tx];
        __syncthreads();
        UNROLL_LOOP
        for (int k = 0; k < TILE; ++k)
        {
            sum += rows[ty][k] * cols[tx][k];  // cols[tx][k]: lanes read a column, TILE words apart without PAD
        }
        __syncthreads();
    }
    if (i < ni && j < ni)
    {
        c[i * ni + j] = beta * c[i * ni + j] + alpha * sum;
    }
}
