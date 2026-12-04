# Whole-Application Energy Modeling

While `EnergyProbesCuda` calibrates and validates single kernels launched back to back, real CUDA applications interleave kernels of varying durations with host–device memory copies, host compute gaps, context creation, and post-exit teardown. `tools/app_energy.py` measures whole CUDA processes via NVML and predicts their energy by combining the kernel model (`EnergyModel` / `energy_predictor.py`) with three application-level probe terms (`apps/AppProbes.cu`).

---

## 1. Measurement and Idle/Copy State Machine

### Process vs. Post-Exit Integration (`app_energy.py measure`)

`measure` retains a background primary CUDA context on the target GPU (matching a persistent compute node), waits for deep idle before each run, samples NVML at 100 Hz, and integrates board power past process exit until power returns within 1 W of pre-run deep idle (`TAIL_S = 9 s` minimum). Subtracting the pre- and post-run idle levels makes total energy invariant to NVML's averaging window. The integral is split at `exit + averaging_delay_s`:

- **Process energy (`process_j`)**: Energy drawn between process start and exit.
- **After-exit energy (`after_exit_j`)**: Energy drawn above deep idle while the driver tears down allocations and holds the GPU awake after exit.

### Application Probes (`apps/AppProbes.cu` & `app_energy.py probes`)

`AppProbes` characterizes three non-kernel behaviors (stored under `"application"` in `models/rtx3090.model.json` via `build_model.py --application`):

1. **Context & Idle Transitions (`context` probe)**:
   - **Deep idle (`deep_idle_w`)**: ~41–42 W on RTX 3090 (even with an inactive retained context).
   - **Wake-up delay (`wake_s`)**: ~0.53 s from process start until the first CUDA runtime call creates the context and wakes the GPU.
   - **Awake idle (`awake_idle_w`) & exponential fall (`fall_s`)**: After a kernel ends, power drops from `sleep_kernels_w` (~106 W at 56 °C) to `awake_idle_w` (~103 W) with time constant `fall_s` (~0.4 ms).
   - **Idle timer (`idle_timer_s`) & exit hold (`exit_delay_s`)**: Without GPU work, the GPU stays in `awake_idle_w` for ~17.6 s (or ~3.0–3.4 s after process exit, whichever comes first) before returning to deep idle.
2. **Copy Power (`copy` probes)**: Back-to-back 256 MiB pseudorandom transfers (`h2d`/`d2h` pageable & pinned at ~111 W, 10.6–13.2 GB/s; `d2d` pinned at ~208 W, 418 GB/s).
3. **NVML Sensor Filter (`nvml_filter`)**: Infers NVML's moving-average window $W$ and refresh period $U$ from the step decay at the end of steady copy probes ($W \approx 1.0\text{ s}, U \approx 0.5\text{ s}$ on RTX 3090; instantaneous on RTX 2080 Ti).

---

## 2. Profiling and Timeline Prediction

1. **`app_energy.py profile`**:
   - Runs the application once under **Nsight Systems** (`nsys`) to capture exact GPU timestamps/durations of every kernel and `cudaMemcpy`/`cudaMemset`, plus the first CUDA API call (`context_s`).
   - Runs **Nsight Compute** (`ncu --clock-control none --cache-control none`) to collect the model's hardware counters and SASS per-opcode counts (`sass__inst_executed_per_opcode*`). Applications with thousands of launches profile `windows` evenly spaced bursts of `window` consecutive launches (first and last included) and linearly interpolate counters by per-kernel launch index while keeping each launch's exact `nsys` duration.
2. **`app_energy.py score`**:
   - Charges the in-situ awake baseline once over the union of busy GPU intervals (`busy_union`), so concurrent kernels and copies on separate streams never double-count static power.
   - Adds each kernel's predicted dynamic energy (optionally refined by `opcode_table` per-opcode corrections, using active thread lanes for `alu`/`fma`/`fp16` pipes) and each copy's above-baseline energy adjusted to run temperature.
   - Scales traced host gaps proportionally when `nsys` overhead exceeds measured wall time, prices every idle gap via `gap_energy()`, and passes the full power timeline through `nvml_view()` (boxcar window $W$ + sample-and-hold $U$ averaged over phase) so predicted `process_j` reflects the exact same exit smearing as NVML's sensor.

---

## 3. Rodinia 3.1 Results (RTX 3090, 1200 MHz)

Evaluated on 8 unmodified Rodinia 3.1 CUDA applications (`apps/rodinia.json`, none used in model fitting):

| Application | Launches | GPU Busy | Measured Process (J) | Model (`nvml_view`) | Unfiltered | + Opcode Table | Antepara Form |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian` | 8,190 | 88 % | 494.7 | -3.0 % | +1.2 % | +1.3 % | -48.1 % |
| `lud` | 3,070 | 70 % | 490.4 | +2.0 % | +10.8 % | +11.5 % | -24.1 % |
| `hotspot` | 5,000 | 64 % | 1,028.8 | +4.6 % | +6.3 % | +3.0 % | -44.5 % |
| `particlefilter` | 76 | 97 % | 1,481.6 | -0.6 % | +1.7 % | +2.2 % | -60.7 % |
| `lavaMD` | 1 | 79 % | 549.3 | +0.2 % | +3.7 % | +2.2 % | -25.4 % |
| `streamcluster` | 1,790 | 20 % | 1,606.9 | +0.0 % | +1.0 % | +1.0 % | -52.5 % |
| `needle` | 2,047 | 30 % | 239.3 | -4.9 % | +2.2 % | +2.2 % | -52.9 % |
| `pathfinder` | 100 | 2 % | 1,208.2 | -0.3 % | +1.1 % | +1.1 % | -57.2 % |
| **Mean \|Error\|** | | | | **1.9 %** | **3.5 %** | **3.0 %** | **45.7 %** |

- **Why `nvml_view` resolves `lud`**: `lud` finishes at ~226 W right at process exit; NVML's 1 s window + 0.5 s hold shifts ~45 J across the exit boundary into `after_exit_j`. Passing the predicted timeline through the same filter reduces `lud`'s apparent +10.8 % process error to **+2.0 %** (standalone `lud_internal` diagnostics in `kernels/LudParts.cu` confirm +4.7 % total / +9.3 % dynamic error, independent of smooth vs. random input matrices).
- **Opcode Table & Coverage**: `hotspot` mixes FP32 stencil data with FP64 literals (`F2F`, `DADD`, constant `DFMA`); applying `opcode_table` cuts its unfiltered error from +6.3 % to +3.0 %. Direct opcode coverage rises from 23–77 % (`own`) to 34–95 % with the opcode table, with **0 %** in unprobed pipes across all 8 applications.
- **Comparison with Antepara et al. (SC'25) Form**: Folding awake static power into full-rate marginal per-byte / per-FLOP coefficients under-predicts by 24–61 % whenever kernels run below peak bandwidth or the GPU idles awake between launches (~60 W above deep idle on RTX 3090).

---

## 4. Running Whole-Application Evaluation

```bash
B=../../../third_party/rodinia_build
apps/build_rodinia.sh ../../../third_party/rodinia_src/gpu-rodinia/cuda "$B" sm_86
python3 apps/make_inputs.py "$B/inputs"

python3 tools/app_energy.py probes  --device 0 --build "$B" --out my_gpu.app.json
python3 tools/app_energy.py measure --device 0 --build "$B" --apps apps/rodinia.json --app-model my_gpu.app.json --out Run
python3 tools/app_energy.py profile --device 0 --build "$B" --apps apps/rodinia.json --model models/rtx3090.model.json --out Run
python3 tools/app_energy.py score   --model models/rtx3090.model.json --app-model my_gpu.app.json --run Run --apps apps/rodinia.json
```

Use `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU systems (`apps/device_select.cpp` wraps `main` and `cudaSetDevice` via `APP_CUDA_DEVICE` so unmodified Rodinia binaries run on the chosen GPU without hiding CUDA initialization from `nsys`).
