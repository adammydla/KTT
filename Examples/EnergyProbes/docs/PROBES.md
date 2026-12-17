# Probes, Events, and Calibration Reference

This document describes how `EnergyProbes` isolates GPU activity in microbenchmarks, extracts hardware events, fits event prices, and handles architectural differences across Volta through Blackwell/Rubin. For CLI usage and tuner integration, see [../README.md](../README.md).

---

## 1. How a Probe Measures Energy

Every probe launches `--blocks-per-sm` $\times$ `--block-size` threads per SM (default $4 \times 256$) and runs a **time-bounded** loop for `--launch-ms` (default 200 ms) using `%globaltimer`, accumulating its exact operation count into a device buffer cleared once per configuration.

- **Power Settling (`--settle monitor`, default)**: KTT repeats launches for at least `--min-time-ms` (10 s) up to `--max-time-ms` (30 s). Using the background `NvmlMonitor` trace, the last 4 s are divided into 1 s bins; the run stops early once both half-window drift and the standard error of the bin means fall within `--settle-sem-pct` (0.5 %). `--settle ktt` uses KTT's legacy sample-band check (`--max-power-diff`, 60 s cap).
- **Short Sample-Buffer Reads (`--power-reading auto|buffer|usage`)**: On Ampere and newer, `nvmlDeviceGetPowerUsage` reports a 1 s moving average updated every 0.5 s, requiring 4 s validation windows. `NvmlMonitor` also drains `nvmlDeviceGetSamples` (`NVML_TOTAL_POWER_SAMPLES`, ~20 ms cadence under load) every 0.25 s; `--tune-measure` uses 1 s buffer windows automatically when supported (matching 4 s `usage` ordering on 100 % of pairs > 2 % apart), falling back to `usage` otherwise.
- **Temperature-Compensated Sleep Baseline**: `probeSleep` keeps all warps resident in `nanosleep` at the locked SM clock while issuing almost nothing. A sleep baseline runs after every probe group so sleeps span the run's thermal range; `Analysis.cpp` fits a linear temperature slope (typically 0.25–0.6 W/°C when sleeps span $\ge 2\ ^\circ\text{C}$, clamped to $[0, 5]$ W/°C) and evaluates each probe row above the baseline at its own temperature.
- **Duty-Cycle Regression**: Most probes run interleaved at duties 100 % and 25 %. Memory probes issue `--burst-accesses` (64) operations and `nanosleep` for the idle fraction; compute and sub-sector probes use synchronized `%globaltimer` windows (`IdleForDutyWindow`) so warps sleep together instead of saturating shared pipelines at low duty. Fitting dynamic power against access rate separates per-access energy (slope) from fixed activation power (intercept). If $|\text{fixed\_w}|$ exceeds `FIXED_POWER_LIMIT` (50 %) of full-rate dynamic power—or for single-duty probes—the duty-100 energy per access is used directly.
- **Clock Guard**: Rows whose SM clock deviates from the sleep baseline by more than `ClockTolerance` (2 %) have their energy withheld.
- **Per-SM Stripe Isolation & Footprints**: Thread 0 claims an exclusive per-SM slot via `%smid` so concurrent blocks on an SM never share cache lines. Footprints come from MT4G cache sizes, as powers of two: at most a quarter of the L1, at most 3/8 of the L2 (or of an L2 segment), and at least $8\times\text{L2}$ and 256 MiB for DRAM. The blocks of `locality`, `sub-sector` and `write-path` share one walk over the whole grid, so a block can re-read what another one has just brought into L2. Their DRAM footprint is at least $32\times\text{L2}$ (2026-12-16; unchanged on the RTX 3090 and RTX 2080 Ti, 1 GiB instead of 256 MiB with the 32 MiB L2 of an RTX 4060 Ti, where half of the stream's sectors came from L2). Checked on the RTX 3090 by varying the footprint: DRAM served 71 % of the load stream's sectors at 5 times the L2, 87 % at 11, 94 % at 21 and 97 % at 43 times. An L2 footprint of 2/3 of the L2 sent 18–59 % of the stores' sectors to DRAM, one of 1/3 none. Across footprints, `tools/check_sass.py` verifies that compiled SASS differs in at most one immediate.
- **Bounded Chaotic Payloads**: Memory buffers hold pseudorandom 32-bit words; FP32 chains iterate $x \leftarrow x^2 - 1.9$ on $[1, 1.5)$ and integer chains iterate an LCG so datapath bits toggle realistically without overflow or NaN.

---

## 2. Probe Groups

`ProbePlan.cpp` defines 12 default calibration groups (265 configurations / 171 probes on `sm_86`) and 10 optional diagnostic/extension groups (`--only <group>`):

| Group | Kernel | Scope | What It Exercises |
|---|---|---|---|
| `global` | `probeGlobal` | default | Coalesced `LDG` (4/8/16 B) at L1, L2, DRAM + loop-only reference (`LOAD_OP=7`); `STG` (4/8/16 B), `RED`, and `ATOMG` (4 B) at L2 and DRAM |
| `compute` | `probeCompute` | default | 4 independent chains/thread of `FFMA` (`x*x+c` and 3-register `ffma3`), `DFMA`, `IMAD`, `HFMA2`, `HMMA`, `IMMA` (`sm_80+`), `MUFU.RSQ`+`FFMA`, empty loop, `SHFL`, `BAR.SYNC`, unrolled-1 `FFMA` loop, and runtime-indexed 32-register `FFMA` |
| `shared` | `probeShared` | default | Conflict-free 16 B `LDS.128`, `STS.128`, and 4 B `ATOMS.ADD` |
| `latency` | `probeLatency` | default | Dependent pointer-chasing 4 B loads (1, 4, 16 chains $\times$ 1, 2, 4, 8 warps/block) at L2 and DRAM (duty 100), sweeping steady DRAM rates (100–900 GB/s) |
| `rows` | `probeLatency` (`ROWS=1`) | default | Per-thread row walks of 4 B DRAM loads across distinct DRAM pages (1, 2, 4, 8 warps/block, duty 100); at `--blocks-per-sm 1` adds 170–280 GB/s row walks. Only working threads have a row (2026-12-17), so the walk is half of the DRAM footprint at least, whatever number of warps work (`--dry-run` prints it). Before, 1 working warp of 8 walked an eighth of it: 20 MiB on an RTX 5050 and 17 MiB on an RTX 4060 Ti, inside their L2. Measured on the RTX 3090, where both versions read DRAM: 16 of 32 working warps per SM cost 12–15 % more per access (254 instead of 327 GB/s), 8 of 32 cost 2–7 % more, the others within about 2 %; a model built from the new rows is as good (2.72 against 2.73 % error on kernels left out) |
| `banks` | `probeSharedBanks` | default | Shared 4 B and 16 B loads/stores at 1-way and 8-way bank-conflict degrees |
| `constant` | `probeConstant` | default | Uniform `LDC` hits at constant L1 (1 KiB) and misses to L1.5 (32 KiB) |
| `locality` | `probeScatter` | default | 16 B loads/stores in contiguous streams vs. scattered 32 B (`run32`) and 128 B (`run128`) runs |
| `sub-sector` | `probePartial` | default | 4 B and 8 B strided per-sector accesses (adjacent vs. scattered sectors) |
| `write-path` | `probePartial` | default | Partial dirty-sector writes (1 or 8 words/sector; 1, 2, or 4 sectors per L2 request; duty 100) |
| `misaligned` | `probeGlobal` | default | Stream loads/stores shifted by 16, 32, 64, or 96 B off 128 B cache-line boundaries (duty 100) |
| `writes` | `probeWrite` | default | Read+write copy streams, in-place read-modify-write (dirty eviction), and local-memory `LDL`+`STL` spills |
| `lanes` | `probeCompute` | optional | Divergent `FFMA` and `IMAD` with 1 or 8 active lanes per warp (prices `inst inactive lanes` when thread counters are present) |
| `opcodes` | `probeCompute` (`OP=17`) | optional | 19 individual SASS opcodes (`FADD`, `FMUL`, `FFMA`, `DADD`, `DMUL`, `DFMA`, `IADD3`, `LOP3`, `SHF`, 6 `MUFU.*`, `I2FP`, `F2I`, `POPC`, `F2F`), plus `-const` operand variants for opcodes 1–7 (`tools/opcode_energy.py`); since 2026-12-17 also 6 simple ones: `IMNMX`, `FMNMX`, `ISETP`+`SEL`, `FSETP`+`FSEL`, `IADD3` with three and additions/`LOP3` with two operands |
| `reuse` | `probeCompute` (`OPCODE=3,20..22`) | optional | 3-register `FFMA` with 0, 0.75, or 1.5 `.reuse`-cached operands per instruction; enters the model fit when all 4 probes are present |
| `mix` | `probeGlobal` | optional | Global loads paired with 4 or 16 3-register `FFMA`s per access (additivity check) |
| `saturate` | `probeGlobal` | optional | L2/DRAM streaming loads paired with 2 or 8 extra L1-hit or shared-memory loads per access |
| `broadcast` | `probeSharedBanks` | optional | Shared 4 B and 16 B loads with 2, 16, or 32 lanes sharing one address |
| `bypass` | `probeGlobal` (`OP=1`) | optional | `ld.global.cg` (4 B, 16 B) bypassing L1 at L2 and DRAM |
| `l1broadcast` | `probeGlobal` | optional | Global L1 loads (4 B, 16 B) with 2, 16, or 32 lanes reading one element (fitted when `L1 read wavefront` is collected) |
| `l1stride` | `probeGlobal` | optional | L1 loads with 32, 128, or $128 + W$ byte lane strides, separating tag-line lookups from L1 bank-conflict wavefronts |
| `tensor` | `probeCompute` (`OP=14..16`) | optional | `DMMA` (FP64), sparse `HMMA.SP` (2:4, `sm_80+`), and native FP8 `QMMA` (`sm_89`, `sm_12x`) checks |

> [!IMPORTANT]
> On GPUs whose SM count shares a large power-of-two factor with the L2 sector count (`64, 80, 144` SMs), grid-numbered walks in `locality`, `sub-sector`, and `write-path` cover less than $4\times\text{L1}$ per SM at the L2 footprint. `ProbePlan.cpp` automatically omits those 28 L2 rows and warns in `--dry-run`.

---

## 3. The 36 Model Events and Fitting

`tools/energy_events.py` and `EnergyModel.cpp` compute identical counts for 36 events across 6 subsystems (`energy_breakdown.py`):

1. **Compute (`7` events)**: `inst alu`, `inst fma (fp32, imad)`, `inst fp16` (subtracting `fma_type_fp16` on GA10x+ where FP16 shares the FMA pipe, and adding `tensor_op_hmma_type_hfma2` on GA100/GH100), `inst fp64` (including `DMMA` on GA100/GH100/GB100 tensor pipes), `inst tensor` (HMMA), `inst tensor imma` (INT8 `IMMA`, priced as `inst tensor` when absent), `inst xu (mufu)`. `alu`, `fma`, and `fp16` use predicated-on thread instructions $/ 32$ so predicated-off guarded moves cost near zero.
2. **Instruction Issue (`6` events)**: `inst lsu shared`, `inst lsu global`, `inst lsu other`, `inst tex` (unpriced warning event), `inst other` (branches, uniform/control ops, NOP padding), and `inst inactive lanes` ($\max(0, \text{warp\_inst} - \text{thread\_inst}/32)$, pricing branch-divergent warp overhead without penalizing predicated-off instructions).
3. **L1 / Shared Memory (`8` events)**: `L1 sector` (global + local ld/st), `L1 read wavefront` (`l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum`, aliased to `..._mem_lgds_cmd_read.sum` on Hopper/Blackwell), `L1 tex sector`, `shared ld wavefront`, `shared st wavefront`, `shared ld conflict`, `shared st conflict`, `shared atom wavefront`.
4. **Constant Cache (`2` events)**: `const request` (`idc__requests.sum`), `const L1 miss` (`idc__requests_lookup_miss_tag_miss.sum`).
5. **L2 Cache (`6` events)**: `L2 read sector`, `L2 write sector`, `L2 read request`, `L2 write request`, `L2 atom sector`, `L2 red sector`.
6. **DRAM & Miss Traffic (`7` events)**:
   - `L2 read miss request` (tag lookup misses + atomic/reduction misses),
   - `L2 sector miss request` ($\max(0, R_{\text{read}}\min(1, D_{\text{read}}/S_{\text{read}}) - M_{\text{read}})$, requests hitting an L2 tag but fetching an uncached sector from DRAM; requires $\ge 0.05$/access to enter NNLS),
   - `L2 partial write miss request` ($\max(0, M_{\text{write}} + M_{\text{atom}} - D_{\text{write}}/4)$),
   - `DRAM read sector`, `DRAM write sector`,
   - `DRAM busy ns`: $t_{\text{ns}}\cdot(1 - e^{-\text{rate}_{\text{GB/s}} / S_{\text{busy}}})$ with default $S_{\text{busy}} = 95\text{ GB/s}$ (verified per GPU by `busy_scale_scan`), modeling DRAM power-down exit power,
   - `DRAM row walk ns`: $t_{\text{ns}}\cdot\min\!\left(1, \frac{\text{sector\_misses}}{0.75\cdot D_{\text{read}}}\right)\cdot(1 - e^{-\text{read\_rate}_{\text{GB/s}} / 20})$, modeling open-row power when threads walk separate DRAM pages (requires $\ge 0.005$ ns/access).

### Joint Fitting and Kernel Time Correction

- **Weak probes (2026-12-17)**: A relative error is meaningless for a probe that draws almost nothing. Below 1 % of the sleep baseline its power cannot be told from it, and the probe is left out of the fit; below 5 % its error is divided by that 5 % (times its time) instead of by its own energy. `build_model.py` names such probes. One of the RTX 5050's (`rows-w1`: 0.04 W) had set six other prices to 0, both L2 read prices among them: 32.8 % median probe error, 7.9 % error on kernels left out, instead of 10.3 % and 4.2 %. The RTX 3090 and RTX 2080 Ti have no probe below 5 %, so their models did not change.
- **Joint NNLS (`energy_model.fit`)**: Minimizes relative probe errors alongside `(predicted_dyn - measured_dyn) / measured_total` across calibration `--validate` runs (`KERNEL_WEIGHT = 1.0`, equal share per kernel). Only events exercised above `MIN_EVENTS_PER_ACCESS` (`MIN_PER_ACCESS` for sector-miss and row-walk events) receive non-zero prices.
- **Accurate Kernel GPU Time**: Validation and tuning passes read `gpu__time_duration.sum` for `kernel_s` (not KTT's launch time, which a KTT built with `--power-usage` stretches by a round of NVML calls: 0.6 ms on the RTX 3090, up to 7 ms on another server) and measure `launchgap` after the first sleep baseline so sub-baseline inter-launch gaps (`gap_below_baseline_w`) are accounted for.

---

## 4. Diagnostic Studies & Architectural Portability

- **Single SASS Opcodes & Operand Reuse (`opcode_energy.py`)**: Within one pipe, SASS opcodes vary by up to $2\times$ (`DADD` 0.47$\times$ `DFMA`, 3-input `IADD3`/`LOP3` ~1.7$\times$ loop `alu`), and constant operands cut FMA energy to ~0.43$\times$. Reading one operand from the `.reuse` cache saves ~15 % per `FFMA` (`ffma-reuse1` vs. `ffma-same`), while a second `.reuse` operand adds negligible extra savings; all four `reuse` probes enter the joint fit to center the FMA pipe price (286 pJ on RTX 3090).
- **Shared Broadcasts**: 2-lane shared broadcasts cost nearly the same as 32 distinct words (+1 %), whereas 16- or 32-lane broadcasts cost ~17 % less than wavefront counts predict.
- **The measured part of a window (2026-12-16)**: `--validate` and `--tune-measure` launch a kernel back to back for 4 s or 1 s. Power, wall time per launch and KTT's durations all come from the same part: from the first launch boundary after half of the window to its end (`MeasureWindow`, `NvmlMonitor::Mark`). Before, the power came from the second half and the wall time from the whole window, so an idle pause was charged at the wrong power. On the RTX 4060 Ti server, pauses of 20–190 ms moved single gemm readings by up to 16 %; on the RTX 3090, 99 % of 9,955 saved readings move by less than 2 %.
- **Turing (`sm_75`, RTX 2080 Ti)**: Runs `m16n8k8` HMMA, prices `inst tensor imma` from `inst tensor`, and accounts automatically for Turing's 64 B DRAM sector over-fetch on isolated reads via `dram__sectors_read.sum`.
- **Ada (`sm_89`, RTX 4060 Ti)**: All probes run unchanged; the energies per access are 0.83 times the RTX 3090's in the median (0.66–1.10 for the middle 80 % of the probes), and the sleep baseline is 19 W instead of 115 W. CUDA 12.4 has no `idc__requests_lookup_miss_tag_miss` on AD106 (the metric lists of Nsight Compute 2025.2 and 2026.1 do), so `const L1 miss` counts 0 there; `check_run.py` names counters that a run lacks.
- **Consumer Blackwell (`sm_120`, RTX 5050)**:
  - All probes and counters work (7 counters under their aliases). The energies per access are 0.57 times the RTX 3090's in the median, the sleep baseline is 46 W.
  - 11 of the 12 mechanisms found on the RTX 3090 hold. DRAM draws no fixed power while busy (`DRAM busy ns` gets no price).
  - The ALU has two parts. `smsp__inst_executed_pipe_alu` adds up ALU Heavy and ALU Lite, and ALU Lite is a sub-pipe of FMA Heavy (Nsight Compute's Profiling Guide; GB20x only, not GB100 or GB110). One price for both may be why `pnpoly`, a third of whose instructions are ALU, is overpredicted most. Since 2026-12-17 the profile runs there also count `..._pipe_aluheavy` and `..._pipe_fmaheavy_subpipe_alulite`, and the `opcodes` group has the simple operations; not measured on an RTX 50 yet. On the RTX 3090 they are not cheap: integer and float minimum 299 and 269 pJ per warp instruction, compare + select 288 and 258 (mean of the pair), two-operand add or logic 252, three-register add 379, against an ALU price of 218 pJ. CUDA 13.3 folds a chain of additions with constant operands for `sm_120` (it adds their sum once, outside the loop), so the `iadd3` probes hide every step from it with `Opaque()` since 2026-12-17; before, they measured an empty loop there. `check_sass.py` finds such cases.
  - The sleep baseline does not depend on the number of sleeping warps (8 or 32 per SM: −0.03 W; within 0.6 W on the other three GPUs). Kernels still use about 2 W less than sleep baseline plus prices, at every clock from 900 to 1950 MHz. That points to clock gating while warps wait, which the sleep kernel does not show.
  - NVML sets `sw-power-cap` above about 54 W although the limit is 130 W and the clock holds; `check_run.py` says so and does not count it.
  - CUDA 13.3 miscompiles the 16-step `float2` copy loop of the transpose example for `sm_120` (it reads past the buffer and the GPU faults). `ValidationKernels.cpp` leaves those 24 of 1,784 configurations out there.
- **Hopper, Blackwell, Unified Memory, and Rubin (`sm_90`–`sm_121`)**:
  - `tools/check_chip_metrics.py` verifies counter coverage across all 31 Nsight Compute chip definitions (`gv100` through `gb100/gb110/gb202/gb10b/gb20b`).
  - `check_sass.py` handles Blackwell uniform loop branches (`BRA.U !UP0`), uniform loop timers (`IADD.64` / `ULOP3.LUT`), and reports compiler NOP padding on slow pipes (~3.9 NOPs/DFMA on `sm_103`/`sm_12x`, counted consistently in `inst other`).
  - Unified-memory GB10 (`sm_121`) aliases `lts__d_sectors_fill_device.sum` to `dram__sectors_read.sum` (median 1.000 across 71 DRAM probes on GA102).
  - Blackwell data-center workload power profiles (`power_profiles_enforced`) are recorded by `NvmlMonitor` and checked against the model file during `--tune` and `check_model.py`.
  - Rubin and future GPUs collect probe counters via `tools/ncu_counters.py` (`--ncu-pass`), matching KTT CUPTI counts within 0.5 % median across all counters.
