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
- **RTX 2080 Ti (Turing, `sm_75`, locked at 1200 MHz) — Unified Model (`models/rtx2080ti.model.json`)**:
  - 174 fitted probes + 9 validation kernels (413 configurations) + 6 added clocks (`900–1800 MHz`): **3.6 %** total MAPE, **7.0 %** within-kernel dynamic scatter, picking the measured best in 8 of 9 kernels.
  - Cross-GPU transfer (`check_model.py --other-gpu`) from the RTX 3090 model using a 4-minute `--quick` probe run achieves **4.7 %** total error and **0.9 %** max regret on the 2080 Ti before full calibration.
- **Whole Applications ([docs/APPLICATIONS.md](docs/APPLICATIONS.md))**:
  - Across 8 Rodinia 3.1 CUDA applications, process energy is predicted within **-4.9 % to +4.6 %** (**1.9 %** mean absolute error) through NVML's averaging filter.

---

## Build

Build KTT with NVML power measurement and CUPTI profiling from the KTT root:

```bash
export CUDA_PATH=$(dirname $(dirname $(readlink -f $(which nvcc))))
./premake5 gmake --power-usage --profiling=cupti --no-opencl
cd Build && make config=release_x86_64 -j$(nproc) EnergyProbesCuda
```

For GPUs after Blackwell (e.g., Rubin `sm_107+`) where CUPTI's legacy Profiling API is unsupported, build a lightweight binary without CUPTI/NVML hooks so Nsight Compute can collect probe counters via `--ncu-pass`:

```bash
./premake5 gmake --outdir=BuildNoCupti --no-opencl
cd BuildNoCupti && make config=release_x86_64 -j$(nproc) EnergyProbesCuda
```

Run `EnergyProbesCuda` from its `Build/x86_64_Release` directory. Python calibration/analysis tools require `numpy` and `scipy`; `tools/energy_predictor.py`, `tools/energy_events.py`, and `tools/counter_table.py` use only the Python standard library.

---

## Calibrating a GPU

Lock the SM clock below the GPU's sustained load ceiling (`sudo nvidia-smi -i <gpu> -lgc F,F` + `--clock-locked`, or run as root with `--lock-clock F`), ensure no other processes use the GPU, and set `CUDA_DEVICE_ORDER=PCI_BUS_ID` on multi-GPU hosts. Cache sizes come from an [MT4G](https://github.com/caps-tum/mt4g) JSON file (`models/` includes RTX 3090 and RTX 2080 Ti).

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
  Add `--other-gpu "GPU Name" --write standin.model.json` to scale event prices per subsystem (`compute`, `L1`, `shared`, `L2`, `DRAM`) and adopt the target GPU's baseline and idle powers.
- **Add another SM clock (~17 min per clock, no counter pass needed)**:
  ```bash
  sudo nvidia-smi -i 0 -lgc 1350,1350
  ./EnergyProbesCuda $G --expect-clock 1350 --only global,compute,shared --output Clk1350
  python3 $T/add_clock.py --model my_gpu.model.json --power Clk1350 --output my_gpu.model.json
  ```
  Fits domain scales (`SM`, `L2`, `DRAM`) and sleep baseline at the new clock; pass `--reference CalibClockRun` when clock sweeps come from a separate campaign.

---

## Using the Model in a Tuner

### Command Line

```bash
# Rank configurations from a KTT profiling JSON export or validation CSV (multi-clock CSVs/JSONs supported)
python3 tools/energy_predictor.py --model models/rtx3090.model.json --ktt TuningResults.json --objective energy

# Tune built-in KTT example kernels directly (timing + pruned counter pass, no power pass required). Defaults: up to 300
# configurations timed per kernel by KTT's MCMC searcher (a smaller space is timed whole), counters for
# at most the 50 fastest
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

`EnergyModel` depends only on C++17 STL and `nlohmann::json` (no KTT types in its interface). `EnergyTuner` orchestrates KTT timing, counter-pass pruning, and optional NVML verification (`example/MinimalTuner.cpp`):

```cpp
EnergyModel model(argv[1]);
EnergyTuner energy(tuner);
energy.AddKernel("saxpy", kernel, definition);
tuner.SetSearcher(kernel, std::make_unique<ktt::RandomSearcher>());

// or a whole computation: a composite kernel whose launcher runs several definitions and moves data
// energy.AddComputation("solver", composite, {defA, defB}, launcher);
energy.TimeConfigurations("saxpy", 25);
std::vector<TunedConfiguration> rows = energy.CollectCounters(model.Counters());
// Predict per row: model.Predict(row.counters, row.kernelS, row.temperatureC, row.smClockMHz, true, row.kernel)
const EnergyRecommendation choice = model.Recommend(predictions, EnergyObjective::Energy);
```

### Key Tuner Capabilities

- **Objectives & Constraints**: Minimize `energy`, `edp`, `ed2p`, or `time`, subject to `--max-slowdown PCT` and/or `--max-energy-increase PCT`.
- **Whole computations (`EnergyTuner::AddComputation`, `--tune bicgcomp,sortcomp`)**: A computation is a KTT kernel with its own launcher that runs several definitions, possibly repeatedly, and moves data (KTT's composite kernels). The tuner wraps the launcher in a forwarding `ComputeInterface`, so the user's launcher stays unchanged: it times whole computations (host wall time), profiles each definition's first launch (KTT's CUPTI path profiles one definition per kernel run, so each definition gets its own profiling runs, in which the launches after it are skipped; repeated launches of one definition must have the same sizes and are multiplied), and measures power over whole computations. `EnergyModel::PredictComputation` sums the launches and adds the time between them (copies, host work, KTT's per-launch NVML hook) at the baseline less the measured power between launches; the report shows where the energy of the choice goes. On the RTX 3090 (all 97 configurations of the Bicg computation with 1, 2 or 3 kernels, all 20 of a 24-launch radix sort with a 128 MB upload): energy error 4.1 % / 4.9 % (15.5 % / 11.4 % without the time between launches), pick loss 0.5 % / 0 %; the error is 1.4 % / 1.7 % when the measurement's own wall time is used (the NVML monitor lengthens computations by 4-6 % while it measures).
- **Clock as a tuning parameter (`--tune-clocks LIST`)**: The configurations are timed at every listed SM clock (at the other clocks only the `--counter-budget` fastest, 50 by default; KTT's timing for temperature and clock, plus a one-counter `gpu__time_duration` pass for the time), their counters are collected once at the calibration clock (the counts do not depend on the clock), and every (configuration, clock) pair is priced with the model file's entry for its clock (`tools/add_clock.py`; a clock without an entry is refused unless `--lenient`). Choice, contenders, the Pareto front, `--max-slowdown` and EDP then run over the pairs, and a table shows the best configuration at each clock. Clocks are set with `--clock-command` (`{mhz}`, `{gpu}` = nvidia-smi index) or NVML (root), and restored to `--expect-clock` at the end. Rows that ran more than 2 % off their clock (power limit) are left out. The counter-pass pruning leaves a configuration out only if its bound at every clock is above the best pair. `--predict` on validation runs merged from several clocks chooses over pairs the same way.
- **Memory clock and power limit (`--tune-memory-clocks`, `--tune-power-limits`, `--tune-clocks free`; 2026-12-04)**: The tuner chooses over operating points, SM clock x memory clock x power limit, each set with its command (`--clock-command`, `--clock-free-command`, `--memory-clock-command` / `--memory-clock-reset-command`, `--power-limit-command`) and set back at the end. A memory clock needs an entry in the model file (`tools/add_clock.py` from a probe run at it); at another SM clock its change is combined with the SM clock's prices. A clock between entries (a power-capped or free run) is interpolated; below the lowest entry the lowest entry's prices are used. On the RTX 3090 (9 kernels, measured): 1350 MHz with memory at 5001 MHz used 11.0 % less energy than the best configurations at 1200 MHz, 1200 / 5001 MHz 10 % less (compute-bound kernels 13-17 % less, memory-bound +15-19 %). A power limit with a free SM clock did not help: +16.4 % at 200 W, +2.7 % at 250 W (corrected 2026-12-05, see the next bullets and `handoff/limits_2026-12-05/README.md`). With 8 points the tuner chose 1200 MHz / 5001 MHz / 200 W, measured 19.5 % below the fastest point (`handoff/knobs_2026-12-04/README.md` in the thesis folder).
- **One clock for the whole program (`--clock-scope program`, the default with `--tune-clocks`)**: A program runs at one clock (changing the lock between kernels needs root and seconds), so the clock is chosen for all tuned kernels together: at each clock every kernel takes its lowest-energy configuration, the program's energy is their sum times `--program-weights NAME=COUNT` (launches per run, default 1), and the clock with the lowest sum is used; clocks within 2 sd are measured too, and the measured program decides. The counter pass then compares a configuration only with the best at its own clock. `--clock-scope kernel` keeps one clock per kernel. Replayed on 9 kernels x 24 configurations x 5 clocks, measured: one clock costs 0.3-1.7 % against each kernel at its own clock, the program clock was the best single clock in 83 of 84 three-kernel programs, and the choice loses 0.2-1.7 % (1200 MHz alone: 4.3-6.1 %, the fastest: 11-13 %; `handoff/program_clock_2026-12-04/README.md` in the thesis folder).
- **Trade-off for the whole program**: With several kernels or clocks, `--tune` and `--predict` print the program's time-energy front: at each clock the kernels move from their fastest configuration along their convex hull, the largest energy saving per added time first. A table shows the fastest point, the lowest energy at most 2/5/10/20 % slower, the balanced point (lowest energy x time) and the lowest energy, and whether each saving is told apart from the fastest. With `--clock-scope program`, `--max-slowdown PCT` limits the whole program's time against its fastest point and `--objective edp` takes the balanced point; each kernel's contenders are then at most as slow as its pick. `--measure-front` (with `--tune-measure`) measures every row. The Python predictor (`tools/energy_predictor.py --csv ...`) prints the same table (2026-12-05).
- **Free and power-limited points are timed under load (2026-12-05)**: a short timing burst never reaches the power limit and runs at a higher clock than the GPU holds under load (at 200 W the kernels took 1.47 times as long in the energy window as in the burst). At a point with a free SM clock or a power limit below the GPU's, `--tune` times each configuration in a 300 ms run and takes the second half (`--tune-sustain-ms N`, 0 = the old burst). On a GPU without a clock lock, when the window ran more than 2 % away from the timing's SM clock, or when the row was timed sustained, a power measurement takes the kernel's time from its own window: KTT's mean launch duration there less 25 us (a launch that was host-bound in its burst keeps the burst time unless it outlasts the host's part). At a held lock the counter time stays, as the model was calibrated. Before, the extra time was counted as idle, and free/200 W looked 16 % cheaper than the 1200 MHz lock instead of 16 % dearer (`handoff/limits_2026-12-05` in the thesis folder). Each row is also clamped at its own point's power limit. `--validate` CSVs have `sm_clock_min_mhz`, `sm_clock_max_mhz` and `limited_share` (the window's share of time under a clock limiter).
- **Power limits predicted, not timed (`tools/predict_caps.py`, 2026-12-05)**: from runs of the same configurations at two or more locked SM clocks (or under two power limits), each configuration's time is fitted as $a + b \cdot 1000/f$, the model gives its power at every clock, and a limit holds the highest clock whose power stays under it. On the RTX 3090 the energy under 250 W was predicted within 4 % from locked runs and within 3.5 % from the 350 W and 200 W runs alone, and the best setting was picked right both times; no power limit beat the best locked clock (1350 MHz).
- **Contenders & Short NVML Buffer Verification**: Configurations within $z$ standard deviations (default $z = 2$) of the best predicted objective are returned as `contenders`. `--tune-measure contenders` (capped by `--measure-max`, default 10) measures only those candidates using NVML's 20 ms sample buffer (`nvmlDeviceGetSamples`, 1 s per candidate) where supported, falling back to 4 s `nvmlDeviceGetPowerUsage`. Among measurements within `--measure-margin` (1 %) of the lowest, the model's choice wins, else the lowest measurement (`--measure-tie`, default `lowest` since 2026-12-04; `fastest` keeps the earlier rule, the fastest configuration within the margin). `--measure-warmup-s N` heats the GPU first (opt-in, default off). Tested on 9 kernels (`handoff/final_rule_2026-12-04/README.md` in the thesis folder): the rules differ only on transpose, where `lowest` cut the loss from 2.9 to 1.1 %; the warm-up did not help, and 4 s readings were no better than 1 s.
- **Counter-Pass Pruning**: Enabled by default in `--tune` (`--no-prune` disables). Configurations are profiled fastest first, and one is skipped when a lower bound on its energy is above the best predicted energy so far plus `ContenderMargin`. `--prune power` (default) bounds the energy by the lowest average power predicted so far at that clock, less 10 %, times its time; `--prune safe` uses only the baseline power times 85 % of its time (the bound used before 2026-12-03). `--counter-budget N` profiles at most the N fastest configurations per kernel (default 50; 0: no limit). The output shows the size of each space and the seconds spent timing, profiling and measuring.
- **Large spaces (the defaults since 2026-12-03)**: `--tune` times up to 300 configurations per kernel (`--validate-configs`), by KTT's MCMC searcher (`--tune-search mcmc`; a smaller space is timed whole), and profiles at most the 50 fastest (`--counter-budget 50`); about 2.2 min per kernel with a large space. How many configurations are timed decides the most, and timing is the cheapest stage. On the RTX 3090 (6 kernels with 1,784-18,567 configurations, each strategy run twice, scored against the lowest energy any run measured): 24 random configurations lose 14.3 % (110 s for the 6 kernels), 300 random 4.2 % (18 min), 300 by KTT's MCMC searcher 1.7 % (22 min). The fastest of the same 300 MCMC configurations loses 3.6 %. MCMC samples crowd near the fast end, so the power bound skips fewer of them (169 of 286 profiled) and the counter pass takes most of the time; replayed offline, `--counter-budget 50` keeps every pick and final choice and cuts the counter pass from 169 to 48 configurations per kernel (budget 20 loses 0.1 %, budget 10 0.9 %). With `--tune-clocks`, only the 50 fastest at the counter clock are timed at the other clocks: in every kernel of a 5-clock run, the best configuration at each clock was among the 5 fastest of 24 at 1200 MHz. Against every configuration of two spaces, measured (transpose 1,784, gemm 5,788), the defaults lose 2.9 % and 0.2 % (1.1 % and 0.2 % with the final rule `--measure-tie lowest`, the default since 2026-12-04), and picking the fastest 3.5 % and 12.8 %; gemm's best ranks 21st by time, so a budget below about 25 would miss it. Details: `handoff/large_spaces_2026-12-03/README.md` and `handoff/whole_space_2026-12-03/README.md` in the thesis folder.
- **Pareto Front & Distinguishable Steps**: Reports the full time–energy Pareto front (`front`) and the subset of steps (`step`) that each save more than $2\sigma$ of energy over the previous faster step.
- **Comparing Different Kernels**: Assign each kernel a `group`; cross-group comparisons widen uncertainty by `dynamic_bias_sd_between_kernels`, or `--tune-scale-configs N` (default 8 when tuning multiple kernels) measures $N$ quantile-spaced configurations per kernel to calibrate `KernelScale()`.
- **Baseline Accounting & Power Clamping**: `--accounting awake|above-idle|dynamic` controls baseline attribution; configurations predicted above `--power-limit` clamp to $\text{limit} \times t_{\text{kernel}}$ with `LIMIT_RELATIVE_SD` (2.1 %).

---

## Scope and Limits

- **Fixed-clock regime**: Best where the GPU runs at a locked SM clock below its power cap (one clock, or several with `--tune-clocks`, each with an entry in the model file). On an unlocked GPU riding its power cap, energy tracks $\text{TDP} \times t_{\text{kernel}}$; with clock entries the model still orders 97.6 % of pairs over 2 % apart against 95.2 % for time alone (ValFree1 re-scored 2026-12-05; 26 % energy error then, 5.2 % now). Setting a clock needs root on GeForce cards (`nvidia-smi -lgc`); on datacenter GPUs an administrator can allow users to set application clocks (`nvidia-smi -acp UNRESTRICTED`), and `--clock-command "nvidia-smi -i {gpu} -ac MEM,{mhz}"` then works without root (not tested here).
- **Data-value sensitivity**: Probes use pseudorandom 32-bit words; zero or constant operands toggle fewer bits and draw 15–55 % less dynamic power with identical hardware counters (a per-kernel bias that rarely alters intra-kernel ranking).
- **Unpriced paths**: Texture fetches (`inst tex`), heavily contended atomics, compile-time constant offsets, and Hopper/Blackwell asynchronous `wgmma` / `tcgen05` / TMA instructions emit warnings when encountered; host/system-memory traffic (`lts__t_sectors_aperture_sysmem`) warns above 2 % of L2 sectors and $5\times 10^7$ sectors/s.
- **Whole computations**: Repeated launches of one definition must have the same sizes (KTT profiles one instance per definition and configuration), so multi-level computations such as the Sort2 example's scans or a multi-pass reduction are refused with a note. Launches through `RunKernelAsync` are timed but not profiled. Copies and host work count as time between launches at the measured power between launches (about the baseline; the application model's host-copy powers, 111-112 W, are within 4 % of it on the RTX 3090). KTT's NVML hook adds about 0.6 ms per launch to that time, in the tuning and in the measurement alike.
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
| `tools/counters.json`, `tools/counter_table.py`, `tools/energy_events.py` | Single source of truth for CUPTI counters, chip aliases, and the 36 model events (stdlib-only) |
| `tools/ep_core.py`, `tools/ep_fit.py` | Shared stdlib CSV/JSON/NCU utilities and NumPy validation/scoring helpers |
| `tools/energy_model.py`, `tools/build_model.py`, `tools/fit_busy.py`, `tools/add_clock.py` | Relative-error NNLS / joint fitting, model file builder, DRAM busy-scale scan, and multi-clock domain scaling |
| `tools/energy_predictor.py`, `tools/energy_breakdown.py`, `tools/energy_diagnose.py` | Stdlib CLI/library predictor, per-subsystem energy attribution, and the problems the counters show (scattered loads, row walks, partial writes, bank conflicts, idle lanes, spills) with the energy of their extra events |
| `tools/check_run.py`, `tools/check_model.py`, `tools/check_sass.py`, `tools/check_chip_metrics.py` | Probe run diagnostics, quick GPU model check/transfer, NVRTC SASS verification, and offline chip metric checks |
| `tools/ncu_counters.py`, `tools/merge_counters.py`, `tools/opcode_energy.py` | Nsight Compute `--ncu-pass` counter collection, `--recount` CSV merger, and per-opcode / operand-reuse pricing |
| `tools/predict_caps.py` | What a power limit or the free boost does, predicted from runs at locked clocks or other limits (2026-12-05) |
| `tools/app_energy.py`, `apps/*` | Whole-application idle/copy probes (`AppProbes.cu`), Rodinia builder, Nsight trace/window profiler, and scorer; `measure` also reports `buffer_energy_j` from NVML's 20 ms sample buffer (verified on RTX 3090 GPU 1 for `gaussian` and `lud`: within −2.9 % to +0.1 % of polled `energy_j`) |
| `models/`, `tests/` | Shipped RTX 3090 & RTX 2080 Ti models, MT4G descriptions, and offline `pytest` suite (`python3 -m pytest Examples/EnergyProbes/tests -q`) |
