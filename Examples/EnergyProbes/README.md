# EnergyProbes

`EnergyProbes` is a counter-based GPU energy modeling and autotuning prototype built on KTT for NVIDIA GPUs. It ranks and prices candidate kernel configurations **without measuring board power for every candidate**:

$$\text{Energy} = P_{\text{baseline}}(T, f_{\text{SM}}) \cdot t_{\text{kernel}} + \sum_{e \in \text{Events}} N_e \cdot E_e$$

Each *event* $e$ is a hardware activity counted by CUPTI or Nsight Compute (pipe warp instructions, active/inactive lanes, L1/L2/DRAM sectors and requests, shared-memory wavefronts and bank conflicts, constant-cache hits/misses, and time-weighted DRAM busy / row-walk states). Event prices $E_e$ are calibrated once per GPU and SM clock from microbenchmark *probes* (`kernels/*.cu`) measured through NVML, optionally refined in a joint fit with validation kernels.

> [!NOTE]
> Event prices are statistical proxies fitted by relative-error non-negative least squares (NNLS) against whole-board NVML power at a fixed clock—not isolated physical circuit energies. Historical daily experiment logs are archived in `handoff/docs_archive_pre_refactor_2026-12-02/`.

---

## Accuracy Summary

- **RTX 3090 (Ampere, `sm_86`, locked at 1200 MHz) — Unified Model (`models/rtx3090.model.json`)**:
  - Built from 196 fitted probes plus a joint fit over 23 kernels (6,029 configurations across KTT examples and PolyBench). Evaluated by **leave-one-kernel-out** cross-validation:
  - **2.73 %** mean per-kernel total energy MAPE (**2.80 %** pooled), **5.28 %** within-kernel dynamic scatter (5.0 % pooled in the model file), **6.6 %** between-kernel dynamic bias SD.
  - **0.72 %** mean regret / **4.9 %** max regret on the model's single top pick, and **99.86 %** pairwise ordering accuracy on pairs differing by more than 5 %.
  - Carries 5 added SM clocks (`900, 1350, 1500, 1650, 1800 MHz`), the whole-application idle/copy model (`application`), and the 19-opcode SASS table (`opcode_table`) in one file.
- **Frozen Independent Evaluations (RTX 3090, probe-only pre-joint models)**:
  - `heldout4` (5 unseen PolyBench kernels, 217 configurations): **2.5 %** scatter, **3.5 %** total MAPE, **1.2 %** max regret (vs. **4.8 %** ranking by kernel time alone).
  - `heldout5` (4 unseen KTT example kernels from ATF, Sort, and Sort2, 140 configurations): **5.2 %** total MAPE, **0.9 %** max regret (vs. **5.6 %** by time alone).
- **Final frozen test of the whole pipeline (RTX 3090, 2026-12-04, `heldout6`, protocol written before the runs)**:
  - Two never-used kernels (ATF GEMM with 1.96 M configurations, KTT's memory stress), the default `--tune` with 5 clocks: the final (configuration, clock) was the measured best (**0.0 %** loss); the fastest setup used 13.7 % more energy. Absolute energy: ATF GEMM +9.8 % (a uniform bias, sd 2.9 %), memory stress 2.8 %.
- **Code rewrites the problem finder suggests (`tools/energy_diagnose.py`, 2026-12-04)**: gesummv as a warp per row and syrk with shared-memory tiles used **70 %** and **67 %** less energy (measured), and the model predicted the rewrites from their counters at −68 % and −67 %.
- **RTX 2080 Ti (Turing, `sm_75`, locked at 1200 MHz) — Unified Model (`models/rtx2080ti.model.json`, runs of 2026-12-09/10)**:
  - 196 fitted probes + 9 validation kernels (412 configurations), leave-one-kernel-out: **3.3 %** total MAPE, **7.7 %** within-kernel dynamic scatter, **0.6 %** mean / **3.9 %** max regret. 6 added clocks (`900–1800 MHz`): dynamic bias −2.0 to +2.9 % up to 1650 MHz, +7.9 % at 1800 MHz.
- **RTX 4060 Ti (Ada, `sm_89`, locked at 1200 MHz) — Unified Model (`models/rtx4060ti.model.json`, runs of 2026-12-13/14)**:
  - 197 fitted probes + 9 validation kernels (412 configurations), leave-one-kernel-out: **4.5 %** total MAPE, **6.4 %** within-kernel dynamic scatter, **0.8 %** mean / **5.4 %** max regret. bicg is the outlier (dynamic energy +19 %). One clock only.
  - The frozen `heldout6` test, scored once: the measured best was picked for both kernels (**0.0 %** loss; the fastest configuration of ATF GEMM used 13.7 % more energy). Absolute energy of ATF GEMM: +15.5 % (a uniform bias, sd 2.4 %).
- **RTX 5050 (Blackwell, `sm_120`, locked at 1800 MHz) — Unified Model (`models/rtx5050.model.json`, runs of 2026-12-10/17)**:
  - 195 fitted probes + 23 kernels (727 configurations), leave-one-kernel-out: **3.1 %** total MAPE, **15.7 %** within-kernel dynamic scatter, **0.03 %** mean / **0.6 %** max regret (the fastest configuration: 0.8 % / 6.9 %). 4 added clocks (`900, 1200, 1500, 1950 MHz`).
  - The baseline is 73 % of the energy here, so read the part above it too: its error is 9.8 % per kernel, 2.0 W. The probes overrate it by 13.9 ± 3.0 % in kernels left out of the fit, which the model divides out (`kernel_correction`, see Scope and Limits).
  - 14 kernels were a test with criteria written before the runs, scored once with a model of 9 other kernels: 4.2 % total error and 0.08 % mean regret (the fastest configuration: 1.04 %). The correction, worked out afterwards from the 9 kernels alone, brings the 4.4 % of today's fit to **2.8 %**.
- **Without a calibration of its own (`check_model.py --other-gpu`)**: the RTX 3090 model rescaled with a 4-minute `--quick` run gives 4.3 % total error on the RTX 2080 Ti, 7.8 % on the RTX 4060 Ti and 10.2 % on the RTX 5050. With `--kernels` (8 configurations of each validation kernel, about 10 minutes more) its bias there is measured and divided out: **3.7 %**, **6.4 %** and **3.7 %** (scored on kernels not used for it). Over all nine pairs of the shipped models and other GPUs: 4.3–10.2 % without, 3.7–6.4 % with it. Its first choices are as good as with the GPUs' own models either way (0.6 % mean, 3.9 % and 3.6 % max regret on the first two, 0.08 % and 0.65 % on the RTX 5050's 14 unseen kernels).
- **Whole Applications ([docs/APPLICATIONS.md](docs/APPLICATIONS.md))**:
  - Across 8 Rodinia 3.1 CUDA applications, process energy is predicted within **-4.9 % to +4.6 %** (**1.9 %** mean absolute error) through NVML's averaging filter.

---

## Build

Build KTT with CUPTI profiling from the KTT root:

```bash
export CUDA_PATH=$(dirname $(dirname $(readlink -f $(which nvcc))))
./premake5 gmake --profiling=cupti --no-opencl
cd Build && make config=release_x86_64 -j$(nproc) EnergyProbesCuda
```

> [!IMPORTANT]
> Do not add `--power-usage` (this README asked for it until 2026-12-16). EnergyProbes reads power, temperature and clocks itself (`NvmlMonitor`). With `--power-usage`, KTT reads NVML on a second thread during every launch and waits for the round of calls under way before it returns. Its launch time includes that wait, the GPU idles meanwhile, and a kernel shorter than one round is timed as if it took that long. A round takes 0.5–0.8 ms on the RTX 3090 server, 1.4 ms on the RTX 4060 Ti server and 7 ms on the RTX 2080 Ti server. There `--tune` timed the best configuration of one kernel (1.5 ms) at 5.3 ms and never looked at it. `--tune` and `--validate` print KTT's launch time of an empty kernel (0.006 ms without the hook) and warn when it is above 0.1 ms. A build with `--power-usage` still works; only `--settle ktt` needs one.

CUDA 12.0 or newer. The NVML headers of 12.0, 12.4, 12.9 and 13.0 compile; runs were made with 12.4, 12.9 and 13.3. With CUDA 13, KTT itself needs one change, which this tree has since 2026-12-17: `cuCtxCreate` has a new second parameter (`Source/ComputeEngine/Cuda/CudaContext.cpp` passes `nullptr` there when `CUDA_VERSION >= 13000`; upstream KTT: `0b3c738b`). An older checkout stops at that line. The driver must take the toolkit's CUDA version (`nvidia-smi` shows it), else every kernel fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.

For GPUs after Blackwell (e.g., Rubin `sm_107+`) where CUPTI's legacy Profiling API is unsupported, build a lightweight binary without CUPTI/NVML hooks so Nsight Compute can collect probe counters via `--ncu-pass`:

```bash
./premake5 gmake --outdir=BuildNoCupti --no-opencl
cd BuildNoCupti && make config=release_x86_64 -j$(nproc) EnergyProbesCuda
```

Run `EnergyProbesCuda` from its `Build/x86_64_Release` directory. Python calibration/analysis tools require `numpy` and `scipy`; `tools/energy_predictor.py`, `tools/energy_events.py`, and `tools/counter_table.py` use only the Python standard library.

---

## Calibrating a GPU

Lock the SM clock below the GPU's sustained load ceiling (`sudo nvidia-smi -i <gpu> -lgc F,F` + `--clock-locked`, or run as root with `--lock-clock F`), ensure no other processes use the GPU, and set `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU hosts. Cache sizes come from an [MT4G](https://github.com/caps-tum/mt4g) JSON file (`models/` includes RTX 3090, RTX 2080 Ti and RTX 5050). The nine validation kernels need up to 11.6 GB of host memory in one run. With less free memory the program stops with a message; run the kernel sets one per process then (`all` 2.7 GB, `heldout` 7.1 GB, `heldout2` 4.7 GB). On a GPU with 8 GB, `reduction` needs a process of its own (`--validate all,convolution,pnpoly,heldout2`, then `--validate reduction`).

Pass the locked clock with `--expect-clock F`: the warm-up then checks it under load. NVML may read the nearest clock step (an 1800 MHz lock reads 1792 on an RTX 5050); within 1 % that is the same clock. More than 5 % off, the run stops: the GPU ignores the lock. An RTX 5050 did so after 70 days without a reboot, and only a reboot helped.

```bash
G="--device 0 --clock-locked --mt4g ../../Examples/EnergyProbes/models/NVIDIA_GeForce_RTX_3090.json"
T="../../Examples/EnergyProbes/tools"

# 1. Inspect the plan (no GPU required)
./EnergyProbesCuda $G --dry-run

# 2. Measure probe power (~47 min) and CUPTI hardware counters (~8 min)
./EnergyProbesCuda $G --output Probes
./EnergyProbesCuda $G --profile --output Profile
# (Or with Nsight Compute from BuildNoCupti/x86_64_Release:
#  python3 $T/ncu_counters.py --output Profile -- $G)

# 3. Optional probe groups used in the full unified model
./EnergyProbesCuda $G --only lanes --output Lanes && ./EnergyProbesCuda $G --only lanes --profile --output LanesProfile
./EnergyProbesCuda $G --only reuse --output Reuse && ./EnergyProbesCuda $G --only reuse --profile --output ReuseProfile
./EnergyProbesCuda $G --only rows --blocks-per-sm 1 --output LowRows && ./EnergyProbesCuda $G --only rows --blocks-per-sm 1 --profile --output LowRowsProfile

# 4. Measure validation kernels (~24 min) and verify probe run quality
./EnergyProbesCuda $G --validate all,heldout,heldout2 --output Validation
python3 $T/check_run.py Probes --counters Profile

# 5. Build the unified model file (optionally adding SASS opcodes and application idle/copy model)
python3 $T/build_model.py --power Probes,Lanes --add-power Reuse,LowRows \
    --counters Profile,LanesProfile,ReuseProfile,LowRowsProfile \
    --calibration Validation --fit-kernels Validation --output my_gpu.model.json
```

### Quick Verification, Cross-GPU Stand-In, and Additional Clocks

- **Verify another card of the same GPU (4 min)**:
  ```bash
  ./EnergyProbesCuda $G --quick --output Quick
  python3 $T/check_model.py --model my_gpu.model.json --run Quick [--write adjusted.model.json]
  ```
  Reports `PASS`, `BASELINE` (adjusts baseline power), `SCALED` (common energy factor), or `FAIL`.
- **Stand-in transfer to a different GPU (4 min)**:
  Add `--other-gpu "GPU Name" --write standin.model.json` to scale event prices per subsystem (`compute`, `L1`, `shared`, `L2`, `DRAM`) and adopt the target GPU's baseline and idle powers. The source GPU's clock entries, application model and opcode table are not carried over.
  For absolute energies, also measure the model's bias on a few kernels of the target GPU (about 10 min) and have it divided out:
  ```bash
  ./EnergyProbesCuda $G --validate all,heldout,heldout2 --validate-configs 8 --output Few
  python3 $T/check_model.py --model models/rtx3090.model.json --run Quick --other-gpu "GPU Name" --kernels Few --write standin.model.json
  ```
- **Add another SM clock (~17 min per clock, no counter pass needed)**:
  ```bash
  sudo nvidia-smi -i 0 -lgc 1350,1350
  ./EnergyProbesCuda $G --expect-clock 1350 --only global,compute,shared --output Clk1350
  python3 $T/add_clock.py --model my_gpu.model.json --power Clk1350 --output my_gpu.model.json
  ```
  Fits domain scales (`SM`, `L2`, `DRAM`) and sleep baseline at the new clock; pass `--reference CalibClockRun` when clock sweeps come from a separate campaign. This short probe set is enough with the default `--fit weighted`: on the RTX 5050 it gave 4.0 % total error at 1500 and 1950 MHz, the full set (48 min) 3.8 %. With `--fit ols` it gave an impossible DRAM scale of 1.34.

---

## Using the Model in a Tuner

### Command Line

```bash
# Rank configurations from a KTT profiling JSON export or validation CSV (multi-clock CSVs/JSONs supported)
python3 tools/energy_predictor.py --model models/rtx3090.model.json --ktt TuningResults.json --objective energy

# Tune built-in KTT example kernels directly (timing + pruned counter pass, no power pass required). Defaults: up to 300
# configurations timed per kernel, each chosen from the times so far (a smaller space is timed whole), counters for
# at most 50 of them
./EnergyProbesCuda --tune gemm,coulomb,transpose --model-file ../../Examples/EnergyProbes/models/rtx3090.model.json

# A quick look (the defaults before 2026-12-03): 24 random configurations, no counter budget
./EnergyProbesCuda --tune gemm --validate-configs 24 --tune-search random --counter-budget 0 --model-file ../../Examples/EnergyProbes/models/rtx3090.model.json

# Also choose the SM clock: time at every clock, counters once, price every (configuration, clock) pair; one clock for
# the whole program (--clock-scope program, the default), with gemm launched 10 times per run of the program
./EnergyProbesCuda --device 1 --expect-clock 1200 --tune gemm,coulomb,transpose --model-file ../../Examples/EnergyProbes/models/rtx3090.model.json \
    --tune-clocks 900,1200,1350,1500,1650 --clock-command "sudo -n nvidia-smi -i {gpu} -lgc {mhz},{mhz}" --tune-measure contenders \
    --program-weights gemm=10

# ... trading time for energy: the whole program at most 5 % slower than its fastest point, every row of the trade-off
# table measured
./EnergyProbesCuda ... --tune-clocks 900,1200,1350,1500,1650 --clock-command "..." --max-slowdown 5 --tune-measure contenders --measure-front

# Problems the counters show in a kernel's code, with the energy of their extra events (from --validate runs)
python3 tools/energy_diagnose.py --model models/rtx3090.model.json --validation Validation --kernels gesummv --config best

# Whole computations (KTT composite kernels with their own launcher): every launch priced, plus the time between launches
./EnergyProbesCuda --tune bicgcomp,sortcomp --validate-configs 200 --model-file ../../Examples/EnergyProbes/models/rtx3090.model.json

# Offline C++ prediction on a validation CSV
./EnergyProbesCuda --predict Validation_validation.csv --model-file ../../Examples/EnergyProbes/models/rtx3090.model.json --output Pred
```

### C++ SDK (`EnergyModel.h` + `EnergyTuner.h`)

`EnergyModel` depends only on C++17 STL and `nlohmann::json` (no KTT types in its interface). `EnergyTuner` orchestrates KTT timing, counter-pass pruning, and optional NVML verification (`example/MinimalTuner.cpp`). It measures power through a `PowerMeter` that you pass in (`start`, `mark`, `stop`, `now`; `MonitorMeter` in `GpuSession.cpp` builds one on `NvmlMonitor`). `mark` is called when the measured part of a run begins: `stop` must average from there, so that power and wall time cover the same launches.

```cpp
EnergyModel model(argv[1]);
EnergyTuner energy(tuner);
energy.AddKernel("saxpy", kernel, definition);
tuner.SetSearcher(kernel, std::make_unique<ModelSearcher>());  // ModelSearcher.h; any KTT searcher works

// or a whole computation: a composite kernel whose launcher runs several definitions and moves data
// energy.AddComputation("solver", composite, {defA, defB}, launcher);
energy.TimeConfigurations("saxpy", 25);
std::vector<TunedConfiguration> rows = energy.CollectCounters(model.Counters());
// Predict per row: model.Predict(row.counters, row.kernelS, row.temperatureC, row.smClockMHz, true, row.kernel)
const EnergyRecommendation choice = model.Recommend(predictions, EnergyObjective::Energy);
```

### Key Tuner Capabilities

- **Objectives & Constraints**: Minimize `energy`, `edp`, `ed2p`, or `time`, subject to `--max-slowdown PCT` and/or `--max-energy-increase PCT`.
- **Whole computations (`EnergyTuner::AddComputation`, `--tune bicgcomp,sortcomp`)**: A computation is a KTT kernel with its own launcher that runs several definitions, possibly repeatedly, and moves data (KTT's composite kernels). The tuner wraps the launcher in a forwarding `ComputeInterface`, so the user's launcher stays unchanged: it times whole computations (host wall time), profiles each definition's first launch (KTT's CUPTI path profiles one definition per kernel run, so each definition gets its own profiling runs, in which the launches after it are skipped; repeated launches of one definition must have the same sizes and are multiplied), and measures power over whole computations. `EnergyModel::PredictComputation` sums the launches and adds the time between them (copies, host work) at the baseline less the measured power between launches; the report shows where the energy of the choice goes. On the RTX 3090 (all 97 configurations of the Bicg computation with 1, 2 or 3 kernels, all 20 of a 24-launch radix sort with a 128 MB upload): energy error 4.1 % / 4.9 % (15.5 % / 11.4 % without the time between launches), pick loss 0.5 % / 0 %; re-measured on 2026-12-16 with a warm-up run and a KTT without `--power-usage`, the median error is +0.9 % / −0.4 %.
- **Clock as a tuning parameter (`--tune-clocks LIST`)**: The configurations are timed at every listed SM clock (at the other clocks only the `--counter-budget` fastest, 50 by default; KTT's timing for temperature and clock, plus a one-counter `gpu__time_duration` pass for the time), their counters are collected once at the calibration clock (the counts do not depend on the clock), and every (configuration, clock) pair is priced with the model file's entry for its clock (`tools/add_clock.py`; a clock without an entry is refused unless `--lenient`). The search and the counters run at the listed clock nearest to the model's calibration clock. Choice, contenders, the Pareto front, `--max-slowdown` and EDP then run over the pairs, and a table shows the best configuration at each clock. Clocks are set with `--clock-command` (`{mhz}`, `{gpu}` = nvidia-smi index) or NVML (root), and restored to `--expect-clock` at the end. Rows that ran more than 2 % off their clock (power limit) are left out. The counter-pass pruning leaves a configuration out only if its bound at every clock is above the best pair. `--predict` on validation runs merged from several clocks chooses over pairs the same way.
- **Memory clock and power limit (`--tune-memory-clocks`, `--tune-power-limits`, `--tune-clocks free`; 2026-12-04)**: The tuner chooses over operating points, SM clock x memory clock x power limit, each set with its command (`--clock-command`, `--clock-free-command`, `--memory-clock-command` / `--memory-clock-reset-command`, `--power-limit-command`) and set back at the end. A memory clock needs an entry in the model file (`tools/add_clock.py` from a probe run at it); at another SM clock its change is combined with the SM clock's prices. A clock between entries (a power-capped or free run) is interpolated; below the lowest entry the lowest entry's prices are used. **A clock more than 5 % beyond the entries takes no part in the choice by prediction (2026-12-17)**, only by measurement: with `--tune-measure`, every kernel's fastest configuration there is measured and compared as one program, so `--tune-clocks 1800,free` also says what the default clock would cost. Until then such a point was priced with the nearest entry and could win wrongly: for an RTX 5050 at its default clock (about 2850 MHz, entries up to 1939) the model said 13.0 J, 20.1 J were measured, and 1800 MHz needs 15.9 J. The same on an RTX 3090 with a model cut off at 1350 MHz: 3.8 J predicted at the free clock, 5.8 J measured, 4.4 J at 1350 MHz. `--lenient` compares the predictions all the same. On the RTX 3090 (9 kernels, measured): 1350 MHz with memory at 5001 MHz used 11.0 % less energy than the best configurations at 1200 MHz, 1200 / 5001 MHz 10 % less (compute-bound kernels 13-17 % less, memory-bound +15-19 %). A power limit with a free SM clock did not help: +16.4 % at 200 W, +2.7 % at 250 W (corrected 2026-12-05, see the next bullets and `handoff/limits_2026-12-05/README.md`). With 8 points the tuner chose 1200 MHz / 5001 MHz / 200 W, measured 19.5 % below the fastest point (`handoff/knobs_2026-12-04/README.md` in the thesis folder).
- **One clock for the whole program (`--clock-scope program`, the default with `--tune-clocks`)**: A program runs at one clock (changing the lock between kernels needs root and seconds), so the clock is chosen for all tuned kernels together: at each clock every kernel takes its lowest-energy configuration, the program's energy is their sum times `--program-weights NAME=COUNT` (launches per run, default 1), and the clock with the lowest sum is used; clocks within 2 sd are measured too, and the measured program decides. The counter pass then compares a configuration only with the best at its own clock. `--clock-scope kernel` keeps one clock per kernel. Replayed on 9 kernels x 24 configurations x 5 clocks, measured: one clock costs 0.3-1.7 % against each kernel at its own clock, the program clock was the best single clock in 83 of 84 three-kernel programs, and the choice loses 0.2-1.7 % (1200 MHz alone: 4.3-6.1 %, the fastest: 11-13 %; `handoff/program_clock_2026-12-04/README.md` in the thesis folder).
- **Trade-off for the whole program**: With several kernels or clocks, `--tune` and `--predict` print the program's time-energy front: at each clock the kernels move from their fastest configuration along their convex hull, the largest energy saving per added time first. A table shows the fastest point, the lowest energy at most 2/5/10/20 % slower, the balanced point (lowest energy x time) and the lowest energy, and whether each saving is told apart from the fastest. With `--clock-scope program`, `--max-slowdown PCT` limits the whole program's time against its fastest point and `--objective edp` takes the balanced point; each kernel's contenders are then at most as slow as its pick. `--measure-front` (with `--tune-measure`) measures every row. The Python predictor (`tools/energy_predictor.py --csv ...`) prints the same table (2026-12-05).
- **Free and power-limited points are timed under load (2026-12-05)**: a short timing burst never reaches the power limit and runs at a higher clock than the GPU holds under load (at 200 W the kernels took 1.47 times as long in the energy window as in the burst). At a point with a free SM clock or a power limit below the GPU's, `--tune` times each configuration in a 300 ms run and takes the second half (`--tune-sustain-ms N`, 0 = the old burst). On a GPU without a clock lock, when the window ran more than 2 % away from the timing's SM clock, or when the row was timed sustained, a power measurement takes the kernel's time from its own window: KTT's mean launch duration there less 25 us (a launch that was host-bound in its burst keeps the burst time unless it outlasts the host's part). At a held lock the counter time stays, as the model was calibrated. Before, the extra time was counted as idle, and free/200 W looked 16 % cheaper than the 1200 MHz lock instead of 16 % dearer (`handoff/limits_2026-12-05` in the thesis folder). Each row is also clamped at its own point's power limit. `--validate` CSVs have `sm_clock_min_mhz`, `sm_clock_max_mhz` and `limited_share` (the window's share of time under a clock limiter).
- **Power limits predicted, not timed (`tools/predict_caps.py`, 2026-12-05)**: from runs of the same configurations at two or more locked SM clocks (or under two power limits), each configuration's time is fitted as $a + b \cdot 1000/f$, the model gives its power at every clock, and a limit holds the highest clock whose power stays under it. On the RTX 3090 the energy under 250 W was predicted within 4 % from locked runs and within 3.5 % from the 350 W and 200 W runs alone, and the best setting was picked right both times; no power limit beat the best locked clock (1350 MHz).
- **Contenders & Short NVML Buffer Verification**: Configurations within $z$ standard deviations (default $z = 2$) of the best predicted objective are returned as `contenders`. `--tune-measure contenders` (capped by `--measure-max`, default 10) measures only those candidates using NVML's 20 ms sample buffer (`nvmlDeviceGetSamples`, 1 s per candidate) where supported, falling back to 4 s `nvmlDeviceGetPowerUsage`. Power, wall time and launch count all come from the launches in the second half of that time. Among measurements within `--measure-margin` (1 %) of the lowest, the model's choice wins, else the lowest measurement (`--measure-tie`, default `lowest` since 2026-12-04; `fastest` keeps the earlier rule, the fastest configuration within the margin). `--measure-warmup-s N` heats the GPU first (opt-in, default off). Tested on 9 kernels (`handoff/final_rule_2026-12-04/README.md` in the thesis folder): the rules differ only on transpose, where `lowest` cut the loss from 2.9 to 1.1 %; the warm-up did not help, and 4 s readings were no better than 1 s.
- **Counter-Pass Pruning**: Enabled by default in `--tune` (`--no-prune` disables). The 10 fastest configurations are profiled first, then always the one that promises the lowest energy (`--counter-order guided`, see the next point). One is skipped when a lower bound on its energy is above the best predicted energy so far plus `ContenderMargin`. `--prune power` (default) bounds the energy by the lowest average power predicted so far at that clock, less 10 %, times its time; `--prune safe` uses only the baseline power times 85 % of its time (the bound used before 2026-12-03). `--counter-budget N` profiles at most N configurations per kernel (default 50; 0: no limit). The output shows the size of each space and the seconds spent timing, profiling and measuring.
- **Large spaces (the defaults since 2026-12-17)**: `--tune` times up to 300 configurations per kernel (`--validate-configs`; a smaller space is timed whole) and profiles at most 50 of them (`--counter-budget`); about 2 min per kernel with a large space. How many configurations are timed decides the most, and timing is the cheapest stage. The search (`--tune-search model`, `ModelSearcher.*`) is a Bayesian optimisation: 30 random configurations, then always the one with the largest expected improvement under a Gaussian process of the logarithm of all times so far. Times above 1.4 times the fastest count as just that slow, so that the model learns to tell the fast ones apart. Every fourth step asks for an improvement of at least 20 %, which only little-known regions can promise: the lowest energy need not be near the fastest configuration. A space above 20,000 configurations is seen through a sample of 20,000 that is renewed around the fastest. On seven spaces of the RTX 3090 with every configuration timed (1,784-18,567 configurations, 400 simulated searches each), the lowest predicted energy among the 50 profiled is 0.3 % above the lowest of the space on average, against 1.2 % with the defaults before (KTT's MCMC searcher and the 50 fastest: `--tune-search mcmc --counter-order fastest`); on convolution 0.4 against 4.9 %. In ATF GEMM's space of two million configurations, four searches each ended 4 % (new) and 31 % (MCMC) above the lowest energy found. Random choice loses more: 300 random configurations 4.2 %, 24 random 14.3 % (6 kernels, 2026-12-03). The counters go to the 10 fastest and then always to the configuration that promises the lowest energy (`--counter-order guided`): its time is known, its average power comes from the same kind of model. The best configuration is not always among the 50 fastest (on the RTX 2080 Ti, nbody's is the 55th): replayed on 27 kernel runs of three GPUs with every configuration measured, the final choice loses 0.22 % on average (at most 1.1 %) instead of 0.37 % (4.1 %) with the 50 fastest. With `--tune-clocks`, only the 50 fastest at the counter clock are timed at the other clocks and profiled: in every kernel of a 5-clock run, the best configuration at each clock was among the 5 fastest of 24 at 1200 MHz. Details: `handoff/search_2026-12-17/README.md`, `handoff/large_spaces_2026-12-03/README.md` and `handoff/whole_space_2026-12-03/README.md` in the thesis folder.
- **Pareto Front & Distinguishable Steps**: Reports the full time–energy Pareto front (`front`) and the subset of steps (`step`) that each save more than $2\sigma$ of energy over the previous faster step.
- **Comparing Different Kernels**: Assign each kernel a `group`; cross-group comparisons widen uncertainty by `dynamic_bias_sd_between_kernels`, or `--tune-scale-configs N` (default 8 when tuning multiple kernels) measures $N$ quantile-spaced configurations per kernel to calibrate `KernelScale()`.
- **Baseline Accounting & Power Clamping**: `--accounting awake|above-idle|dynamic` controls baseline attribution; configurations predicted above `--power-limit` clamp to $\text{limit} \times t_{\text{kernel}}$ with `LIMIT_RELATIVE_SD` (2.1 %).

---

## Scope and Limits

- **Fixed-clock regime**: Best where the GPU runs at a locked SM clock below its power cap (one clock, or several with `--tune-clocks`, each with an entry in the model file). On an unlocked GPU riding its power cap, energy tracks $\text{TDP} \times t_{\text{kernel}}$; with clock entries the model still orders 97.6 % of pairs over 2 % apart against 95.2 % for time alone (ValFree1 re-scored 2026-12-05; 26 % energy error then, 5.2 % now). Setting a clock needs root on GeForce cards (`nvidia-smi -lgc`); on datacenter GPUs an administrator can allow users to set application clocks (`nvidia-smi -acp UNRESTRICTED`), and `--clock-command "nvidia-smi -i {gpu} -ac MEM,{mhz}"` then works without root (not tested here).
- **The kernels' own correction (`kernel_correction` in the model file, 2026-12-17)**: kernels can use less energy above the baseline than the probes' prices say. `tools/build_model.py` measures this bias on kernels left out of the fit, each kernel counting once. Where it is more than 2 standard errors from 0 (and comes from at least 5 kernels), the predictors divide every kernel's energy above the baseline by 1 + bias; the prices themselves stay the probes'. Today only the RTX 5050 has one (1.139); the RTX 3090 (+2.7 ± 1.4 %), RTX 4060 Ti (+3.4 ± 2.3 %) and RTX 2080 Ti (−0.4 ± 2.3 %) have none. The rule was written before the test: over the four GPUs it lowers the left-out error without raising it on any. A model carried over to another GPU (`--other-gpu`) leaves its correction behind. A bias in watts instead of a factor described other clocks better but unseen kernels worse; a factor per clock was worse too. The price of the factor: one value does not fit all clocks, so the choice of configuration and clock on the RTX 5050 loses 0.68 instead of 0.43 % (`handoff/rtx5050_fixes_2026-12-17` in the thesis folder).
- **Data-value sensitivity**: Probes use pseudorandom 32-bit words; zero or constant operands toggle fewer bits and draw 15–55 % less dynamic power with identical hardware counters (a per-kernel bias that rarely alters intra-kernel ranking).
- **Unpriced paths**: Texture fetches (`inst tex`), heavily contended atomics, compile-time constant offsets, and Hopper/Blackwell asynchronous `wgmma` / `tcgen05` / TMA instructions emit warnings when encountered; host/system-memory traffic (`lts__t_sectors_aperture_sysmem`) warns above 2 % of L2 sectors and $5\times 10^7$ sectors/s.
- **Whole computations**: Repeated launches of one definition must have the same sizes (KTT profiles one instance per definition and configuration), so multi-level computations such as the Sort2 example's scans or a multi-pass reduction are refused with a note. Launches through `RunKernelAsync` are timed but not profiled. Copies and host work count as time between launches at the measured power between launches (about the baseline; the application model's host-copy powers, 111-112 W, are within 4 % of it on the RTX 3090).
- **Residual kernel biases**: Even under leave-one-kernel-out joint fitting, L1 row-walk kernels (`syrk`, `syr2k`) and streaming kernels (`bicg`, `radixoffsets`) retain biases of +8 % to +18 %; measure a few configurations (`KernelScale`) before comparing distinct kernels.

---

## Repository Layout

| Path | Responsibility |
|---|---|
| `EnergyProbes.cpp`, `Modes.h`, `Options.*` | Entry point, probe execution/offline `--analyze` mode, and table-driven CLI parser |
| `Common.*`, `Hardware.*`, `CounterTable.*`, `Rows.*`, `Analysis.*` | Shared math/CSV/JSON helpers, MT4G cache footprints, CUPTI counter canonicalization, row serialization, and temperature-compensated duty regression |
| `NvmlMonitor.*`, `GpuSession.*` | Background NVML polling + 20 ms sample-buffer reader, clock locking, board/power-profile checks, and KTT tuner setup |
| `ProbePlan.*`, `ProbeKernels.*`, `kernels/*.cu` | 22 probe groups, NVRTC kernel composition, and SASS-verified CUDA microbenchmarks |
| `Validation.cpp`, `ValidationKernels.*` | `--validate` and `--recount` modes across 23 KTT & PolyBench kernels, plus the frozen `heldout6` set (ATF GEMM, KTT memory stress; 2026-12-04) and the `advice` rewrites (`kernels/Advice.cu`) |
| `EnergyModel.*`, `EnergyTuner.*`, `Tune.cpp`, `example/MinimalTuner.cpp` | Standalone C++ energy predictor, KTT two-pass tuner helper, `--tune` / `--predict` modes, and minimal SDK example |
| `ModelSearcher.*`, `ConfigurationModel.h` | The search of `--tune`: a `ktt::Searcher` that learns from every configuration it times, and its Gaussian process (header-only, no KTT), which also chooses what `EnergyTuner` profiles |
| `tools/counters.json`, `tools/counter_table.py`, `tools/energy_events.py` | Single source of truth for CUPTI counters, chip aliases, and the 36 model events (stdlib-only) |
| `tools/ep_core.py`, `tools/ep_fit.py` | Shared stdlib CSV/JSON/NCU utilities and NumPy validation/scoring helpers |
| `tools/energy_model.py`, `tools/build_model.py`, `tools/fit_busy.py`, `tools/add_clock.py` | Relative-error NNLS / joint fitting, model file builder, DRAM busy-scale scan, and multi-clock domain scaling |
| `tools/energy_predictor.py`, `tools/energy_breakdown.py`, `tools/energy_diagnose.py` | Stdlib CLI/library predictor, per-subsystem energy attribution, and the problems the counters show (scattered loads, row walks, partial writes, bank conflicts, idle lanes, spills) with the energy of their extra events |
| `tools/check_run.py`, `tools/check_model.py`, `tools/check_sass.py`, `tools/check_chip_metrics.py` | Probe run diagnostics, quick GPU model check/transfer, NVRTC SASS verification, and offline chip metric checks |
| `tools/ncu_counters.py`, `tools/merge_counters.py`, `tools/opcode_energy.py` | Nsight Compute `--ncu-pass` counter collection, `--recount` CSV merger, and per-opcode / operand-reuse pricing |
| `tools/predict_caps.py` | What a power limit or the free boost does, predicted from runs at locked clocks or other limits (2026-12-05) |
| `tools/app_energy.py`, `apps/*` | Whole-application idle/copy probes (`AppProbes.cu`), Rodinia builder, Nsight trace/window profiler, and scorer; `measure` also reports `buffer_energy_j` from NVML's 20 ms sample buffer (verified on RTX 3090 GPU 1 for `gaussian` and `lud`: within −2.9 % to +0.1 % of polled `energy_j`) |
| `models/`, `tests/` | Shipped RTX 3090, RTX 2080 Ti, RTX 4060 Ti & RTX 5050 models, MT4G descriptions of all but the RTX 4060 Ti, and offline `pytest` suite (`python3 -m pytest Examples/EnergyProbes/tests -q`) |
