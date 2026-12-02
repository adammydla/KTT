# EnergyProbes

An energy model for NVIDIA GPUs that lets a tuner pick the kernel configuration that uses the least energy **without
measuring power for every candidate**. The model prices a configuration from its CUPTI counters and its time:

    energy = baseline power x kernel time + sum over events (count x energy per event)

An *event* is a warp instruction of a pipe, a sector served by L1, L2 or DRAM, an L2 request, a shared-memory
wavefront, a constant-cache request, or a nanosecond of DRAM kept awake. The energies per event come from *probes*:
small kernels that keep one part of the GPU busy while KTT measures the board power through NVML.

It is a calibrated, counter-based energy ranking at a fixed clock, not a physical model of each operation: the
prices are statistical proxies fitted to whole-board NVML power. On an RTX 3090 locked at 1200 MHz:

- **Frozen evaluation** (`heldout4`: five PolyBench kernels that calibrate nothing, written before the model change of
  2026-11-17, measured and scored once): the model's choice uses at most 1.2 % more energy than the measured best
  (picking the fastest: up to 4.8 %); within-kernel scatter 2.5 %. Different kernels' biases spread from -15 to +9 %.
  The earlier frozen set (`heldout3`, scored with the previous model: regret 0.9 %, biases -21 to +32 %) is now reused.
- **Kernels from other KTT examples** (`heldout5`: ATF's convolution, Sort's and Sort2's radix-sort kernels, 140
  configurations, scored once with the same model): regret at most 0.9 % (time only: 5.6 %), power error 5.5 %; all
  four are over-predicted by 12-16 % of their dynamic energy.
- **Development and calibration kernels** (the nine example kernels the model was designed and calibrated on, 511
  configurations, scored at the model's clock): regret up to 0.5 %, scatter 6.2 %. These are not independent.
- **One model file per GPU (2026-12-01).** `models/rtx3090.model.json` holds everything for the RTX 3090: the event
  prices at 1200 MHz, the other clocks (900-1800 MHz), the application model and the opcode table. `models/rtx2080ti.model.json`
  does the same for the 2080 Ti. The prices come from a **joint fit**: the probes, plus every sound `--validate` run at
  the calibration clock (23 kernels, 6,029 configurations; probes and kernels weigh the same, each kernel an equal
  share). Only events that some probe exercises get a price. With all validation data in the fit, no test set is
  left, so **scores come from leaving each kernel out** and predicting it from a fit without it; the file's
  uncertainty is computed the same way. Two changes followed the same day:
  - the four FFMA operand-reuse probes joined the fit (FMA 270 to 286 pJ; nbody's bias -6.5 to -2.9 %);
  - a new event, "L2 sector miss request", counts read requests that find their line's tag in L2 but not their sector,
    and so fetch one sector from DRAM each (a thread walking a row of its own; atax1 -14 to -10 %, gesummv -20 to
    -17 %).

  Scores on the 23 kernels, each left out (`handoff/one_model_2026-12-01`):

  | | total MAPE | per kernel | mean \|bias\| | bias sd | scatter | regret mean / max | pairs > 5 % ordered |
  |---|---|---|---|---|---|---|---|
  | probes only (the model of 2026-11-29) | 3.11 % | 3.41 % | 9.0 % | 11.0 % | 5.93 % | 0.74 / 7.0 % | 99.82 % |
  | joint fit + reuse probes | 2.87 % | 2.96 % | 8.0 % | 10.9 % | 5.52 % | 0.77 / 4.9 % | 99.84 % |
  | + sector miss event (shipped) | 2.86 % | 2.89 % | 7.5 % | 10.0 % | 5.46 % | 0.75 / 4.9 % | 99.84 % |

  Within a kernel the dynamic energy is off by 5.2 % (sd); different kernels' biases spread with sd 7.5 % (gesummv
  -17 %, atax1 -10 %, syrk +18 %, bicg +13 %; see Limits). The RTX 2080 Ti (9 kernels, 413 configurations): total
  MAPE 4.4 to 3.6 %, scatter 8.0 to 7.0 %. Older model files are kept in `tests/data/` for the tests of documented
  results; the scores below them are of those files.
- **Model file of 2026-11-29: L1 read wavefronts.** The shipped model is SHA-256 `6ccd32bb...`. It adds the event
  "L1 read wavefront" (counter `l1tex__data_pipe_lsu_wavefronts_mem_lg_cmd_read.sum`: the L1 data stage's wavefronts
  of global and local loads), priced at 127 pJ by the optional `l1stride`, `l1broadcast` and `bypass` probes (run
  `I3_Probes`, added with `build_model.py --add-power`: its probes join those of the P5 runs; its baseline and its repeat
  of the global group are not used). A bank conflict in a global load costs a wavefront per lane involved, while the
  lines of a conflict-free load cost little ("L1 sector" fell from 76 to 22 pJ). It was adopted under a rule written
  before a fresh random sweep (`Sweep2`: the 8 kernels of Sweep1, 250 new random configurations each;
  handoff/sweep_2026-11-29). Against the model before: total MAPE 3.4 to 3.1 % on Sweep2 (Sweep1 3.6 to 3.3 %, the
  held-out runs 4.1 to 3.6 %), regret unchanged on Sweep2 (0 in 6 of 8 kernels, at most 4.2 %), power error against
  NVML 2.5 to 2.3 % at 1200 MHz. syrk's bias rises from 0 to +4 %. Kernels must be profiled with the new counter:
  older runs without it (such as `Validation`) are refused, or count it as 0 with `strict=False`. The frozen
  evaluations above refit their models without the event (`energy_model.py --without-events`). The model before is
  kept in `tests/data/model_68718ea4/`; details: [docs/PROBES.md](docs/PROBES.md), last section.
- **Model file of 2026-11-28.** The model was then SHA-256 `68718ea4...`, built from runs measured with the code of the
  review of 2026-11-27 (`P5_Probes`, `P5_Lanes`; new tensor operands, windowed duty of the sub-sector probes, settle
  monitor). Probe median error 4.3 %; calibration kernels and random sweep: scatter 6.3 %, bias +1.5 %, total MAPE
  3.1 %, max regret 7.0 % (the previous model: 5.9 %, +0.9 %, 2.8 %, 7.0 %; the difference is run-to-run noise). The
  scores above and the results in docs/APPLICATIONS.md are of earlier models; that model (`1820609a`) is kept in
  `tests/data/previous_model/`. Details: [docs/PROBES.md](docs/PROBES.md), last section.
- **Model file of 2026-11-27.** The model was then SHA-256 `1820609a...`: the same runs as `2d90caf0` below,
  rebuilt with the busy event over each probe's launch time (prices within 0.03 %). The tuner now also requests
  `gpu__time_duration.sum` and `smsp__thread_inst_executed.sum`, which `--tune` had not collected (its kernel times
  included KTT's NVML hook, and inactive lanes counted as 0 there). Data-changing fixes of that review:
  [docs/PROBES.md](docs/PROBES.md), last section.
- **Model change of 2026-11-17 (later): inactive lanes.** The shipped model (SHA-256 `2d90caf0...`) adds the event
  "inst inactive lanes" (warp instructions minus thread instructions / 32, from the counter
  `smsp__thread_inst_executed.sum`), priced by the new `lanes` probes: a warp instruction with one active lane costs
  about a third of a full one. Its scores on the recorded runs (counted again with the new counter, power as measured)
  are those of the model before, within 0.3 points: the 19 kernels of `AllMany2` total MAPE 3.0 %, max regret 2.7 %;
  heldout5 max regret 0.9 %. The heldout4 and heldout5 numbers above are therefore of the model before (`09b36a64`);
  any score of the new model on them is a reused evaluation.
- **RTX 2080 Ti** (Turing): the program ran unchanged in four rounds on another server. The shipped model is built
  from the fourth (2026-11-27/28): scatter within a kernel 8.4 %, bias +3.0 %, and the first choice was the measured best
  in 8 of 9 kernels there. The 3090's model, transferred with one 6-minute `--quick` run (`check_model.py
  --other-gpu`), ranked that card's configurations as well as its own calibration.
- **Newer GPUs** (checked offline, 2026-11-30): the counter names exist on Hopper and Blackwell (with aliases), and
  `tools/ncu_counters.py` gets the counters from Nsight Compute where KTT's CUPTI path stops (Rubin): on the RTX 3090
  its counts agree with KTT's within 0.5 % and give the same model.

Details, the data ledger and limits are below and in [docs/PROBES.md](docs/PROBES.md).

## Build

KTT is built with [Premake](https://premake.github.io) (5.0.0-beta1 runs on old C libraries; newer releases need
glibc 2.29 or later). The power path needs NVML and CUPTI, so build with a profiling backend:

```bash
export CUDA_PATH=$(dirname $(dirname $(readlink -f $(which nvcc))))
./premake5 gmake --power-usage --profiling=cupti --no-opencl
cd Build && make config=release_x86_64 -j$(nproc) EnergyProbesCuda
```

The binary is `Build/x86_64_Release/EnergyProbesCuda`; run it from that directory (it finds the kernels of this and
of the other examples relative to it). The Python tools need NumPy and SciPy, except `energy_predictor.py` (standard
library only).

## Calibrating a GPU (once per GPU type and clock, about 80 minutes)

Energy per operation depends on voltage, which follows the clock, so **lock the SM clock**
(`sudo nvidia-smi -i <gpu> -lgc F,F`, then `--clock-locked`; or run as root with `--lock-clock F`). Pick F below the
lowest clock the GPU reaches under load. `--expect-clock SM[:MEM]` (MHz; implied for the SM clock by `--lock-clock`)
makes the program compare the clocks NVML reports under load during the warm-up with the ones set, and warn if one is
off by more than a clock step: NVML lists clock pairs some GPUs do not apply (Fan et al., ICPP'19). Nothing else may
run on the GPU. On machines with several GPUs set
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, so that KTT reads the power of the GPU it runs on (the program checks this).
The cache sizes come from an [MT4G](https://github.com/caps-tum/mt4g) result file (`models/` has the RTX 3090's and the RTX 2080 Ti's).

```bash
G="--device 0 --clock-locked --mt4g ../../Examples/EnergyProbes/models/NVIDIA_GeForce_RTX_3090.json"
./EnergyProbesCuda $G --dry-run                                           # the plan, no GPU needed
./EnergyProbesCuda $G --output Probes                                     # power of every probe      47 min
./EnergyProbesCuda $G --profile --output Profile                          # CUPTI counters per probe   8 min
./EnergyProbesCuda $G --validate all,heldout,heldout2 --output Validation # 9 example kernels         24 min
./EnergyProbesCuda $G --validate heldout5 --validate-configs 100 --output KttMany1   # 4 more examples   25 min
./EnergyProbesCuda $G --validate transpose,atfconv --validate-data zeros --output Zeros # input data zeros (or random)
./EnergyProbesCuda $G --only lanes --output Lanes && ./EnergyProbesCuda $G --only lanes --profile --output LanesProfile  # partly idle warps
./EnergyProbesCuda $G --recount Validation_validation.csv --output ValRecount # counters again, no power
./EnergyProbesCuda $G --validate all,heldout,heldout2 --validate-from Validation_validation.csv --output Val900 # the same configurations again (another clock)
./EnergyProbesCuda $G --only opcodes --output Opcodes && ./EnergyProbesCuda $G --only opcodes --profile --output OpcodesProfile  # single SASS opcodes
./EnergyProbesCuda $G --only banks,broadcast --output Broadcast && ./EnergyProbesCuda $G --only banks,broadcast --profile --output BroadcastProfile  # broadcast shared loads
./EnergyProbesCuda $G --only reuse --output Reuse && ./EnergyProbesCuda $G --only reuse --profile --output ReuseProfile  # operand reuse cache
./EnergyProbesCuda $G --only global,compute,shared,mix,saturate --output Mix && ./EnergyProbesCuda $G --only global,compute,shared,mix,saturate --profile --output MixProfile  # mixed work
T=../../Examples/EnergyProbes/tools
python3 $T/check_run.py Probes --counters Profile                         # is the measurement sound?
python3 $T/build_model.py --power Probes --counters Profile --calibration Validation --output my_gpu.model.json
# a short run of optional groups adds its probes only: --add-power L1 (its counter run last in --counters)
# as shipped (one file per GPU): the validation runs also refine the prices (joint fit, uncertainty from each kernel
# left out), the FFMA reuse probes and the rows probes at one block per SM join the fit, and the opcode table goes
# into the same file
./EnergyProbesCuda $G --only rows --blocks-per-sm 1 --output LowRows && ./EnergyProbesCuda $G --only rows --blocks-per-sm 1 --profile --output LowRowsProfile  # row walks at 170-280 GB/s
python3 $T/build_model.py --power Probes --add-power Reuse,LowRows --counters Profile,ReuseProfile,LowRowsProfile \
    --calibration Validation --fit-kernels Validation --output my_gpu.model.json
python3 $T/opcode_energy.py --power Opcodes --counters OpcodesProfile --model my_gpu.model.json --into my_gpu.model.json
python3 $T/energy_model.py --power Probes --counters Profile --validation Validation   # the fit and its scores
python3 $T/merge_counters.py Validation_validation.csv ValRecount_recount.csv Validation2_validation.csv  # new counters, same power
python3 $T/fit_busy.py --power Probes --counters Profile                  # the DRAM busy scale this GPU allows
python3 $T/opcode_energy.py --power Opcodes --counters OpcodesProfile --model my_gpu.model.json --out my_gpu.opcodes.json
```

- The **probe run** measures 265 configurations (171 probes): every probe at duty 100 % and 25 % (the share of time it
  issues accesses), 10 s each once the power reading is stable (`--settle monitor`, the default since 2026-11-27: the
  program's own NVML check, at most 30 s; `--settle ktt` is KTT's stricter rule, which timed out on noisy readings), with
  a sleeping kernel as the baseline after every group. The energy per access is the slope of power over access rate across the duties.
- The **counter run** collects what each probe executes. Counts are a property of the code, so it uses short windows.
  Where KTT's CUPTI profiling does not work (Rubin and later; the API is deprecated), Nsight Compute collects the same
  counters, from a second build without CUPTI profiling and NVML power usage (about 7 minutes on the RTX 3090):

  ```bash
  cd KTT && premake5 gmake --outdir=BuildNoCupti --no-opencl && cd BuildNoCupti && make config=release_x86_64 EnergyProbesCuda -j8
  cd x86_64_Release && python3 ../../Examples/EnergyProbes/tools/ncu_counters.py --output NcuProfile -- $G   # then --counters NcuProfile
  ```
- The **validation run** measures power, time and counters of random configurations of nine kernels of other KTT
  examples. `build_model.py` takes the model's uncertainty from it.

A model built on one card can be checked on another card of the same type in 4 minutes:
`./EnergyProbesCuda $G --quick --output Quick` and `python3 $T/check_model.py my_gpu.model.json Quick` (PASS, SCALED
with a common factor that `--write` applies, or FAIL).

On a GPU of another type, the same 4-minute run gives a stand-in model until the GPU is calibrated (after Wattchmen,
which transfers its energy table from a fraction of its benchmarks): `check_model.py --model rtx3090.model.json
--run Quick --other-gpu "NVIDIA GeForce RTX 2080 Ti" --write rtx2080ti_transferred.model.json` scales the energies of
each part (compute, L1, shared memory, L2, DRAM) by the median ratio of that part's probes, and takes the run's baseline
and idle powers. On the 2080 Ti's validation run this transferred model had a total error of 4.7 % (its own calibration:
4.5 %; the 3090 model with only the 2080 Ti's baseline: 7.2 %; one factor for everything: 6.2 %) and the same max regret
(0.9 %). Its dynamic energies are rougher (median bias over the kernels +10.5 % against +3.2 %), so calibrate before
comparing different kernels.

### Other clocks (about 17 minutes per clock)

A model is calibrated at one SM clock. Another clock needs no counter run and no refit, only the sleeps and the
global, compute and shared probe groups at that clock:

```bash
sudo nvidia-smi -i 0 -lgc 1350,1350                                       # hold the new clock
./EnergyProbesCuda $G --expect-clock 1350 --only global,compute,shared --output Clk1350                  # 17 min
./EnergyProbesCuda $G --expect-clock 1350 --validate all,heldout,heldout2 --validate-from Validation_validation.csv --output Clk1350Val  # optional: score it
python3 $T/add_clock.py --model my_gpu.model.json --power Clk1350 --calibration Clk1350Val --output my_gpu.model.json
```

- **What `add_clock.py` stores.** One scale per clock domain is fitted on the probes against their energies at the
  calibration clock. The domains are SM (instructions, L1, shared memory, constant cache), L2 and DRAM. The tool also
  stores the baseline of the new clock's sleeps.
- **A model re-measured after the clock runs** (`--reference RUN`): pass a probe run at the calibration clock from the
  same campaign as the clock runs. The scales are then fitted against its energies, not the model file's, so
  run-to-run differences and changed probe code cancel. On the RTX 3090, the clock sweep's own 1200 MHz run gave
  SM x0.972 against model 68718ea4 (HMMA -17 % after its operand change, DFMA -11 %), and every added clock's SM scale
  came out 3-4 % low without the reference.
- **How a prediction uses it.** `energy_predictor.py`, `--predict` and `--tune` price every launch at the clock it
  ran at: the nearest of the calibration clock and the added ones, if within 5 %.
- **Clock as a tuning parameter.** Give the predictor runs at several clocks (`--csv A.csv,B.csv` or
  `--ktt A.json,B.json`). It then picks a configuration and a clock.
- **Why it works** (RTX 3090, 900-1800 MHz, `handoff/clock_sweep_2026-11-19`):
  - event counts do not change with the clock;
  - the energy per event does, by voltage: SM work x0.9 at 900 MHz, x1.03 at 1350, x1.16 at 1500 and x1.8 at 1800;
  - the L2 has a clock of its own;
  - DRAM sectors cost the same at every clock.
- **The scales are the GPU's own.** On the RTX 2080 Ti (2026-11-28) SM work costs x1.15 at 900 MHz and x2.07 at
  1800, the energy per operation is lowest near 1050-1200 MHz, and the L2 clock follows the SM clock. The (configuration,
  clock) choice was within 1.5 % of the cheapest in 8 of 9 kernels (Bicg +7.2 %). A per-clock correction of the
  dynamic bias did not improve that choice on either GPU and is not used.
- **Scores.** On the 9 calibration kernels, scatter and bias of the dynamic energy per clock, for the multi-clock
  model built on 6ccd32bb with `--reference Clk1200_Probes` (handoff/clock_sweep_2026-11-19/models, 2026-11-29):

  | clock | 900 | 1200 (calibration) | 1350 (held out) | 1500 | 1650 |
  |---|---|---|---|---|---|
  | scatter | 5.8 % | 6.0 % | 6.0 % | 6.3 % | 6.7 % |
  | bias | -1.5 % | +0.9 % | +2.3 % | +1.2 % | +3.2 % |
  | power error against NVML | 2.1 % | 2.3 % | 2.4 % | 2.9 % | 2.8 % |

  Given runs at 900-1650 MHz, the model picked the cheapest clock in all 9 kernels (regret mean 0.47 %, at most
  2.9 %). The clock scales hardly moved from the model before (68718ea4, kept as rtx3090_multiclock_68718ea4.model.json),
  whose power errors were 0.1-0.3 points higher at every clock, 1200 MHz included: the difference comes from the
  1200 MHz model.
- **Interpolating scales between clocks does not work:** the rise is not linear in the clock. Measure each clock.
- **Above the power limit there is no fixed clock.** On the RTX 3090 at 1800 MHz most kernels ran at the 350 W limit, so
  `add_clock.py` refuses when a domain has too few probes with an energy.

## Using the model in a tuner

```bash
# the configuration to use, from a KTT output file (JSON) of any tuning run with CUPTI profiling
python3 tools/energy_predictor.py --model models/rtx3090.model.json --ktt TuningResults.json --objective energy
# the same inside a KTT program, demonstrated on the example kernels (time and counters only, no power measurement)
./EnergyProbesCuda --tune gemm,coulomb,transpose --model-file ../../Examples/EnergyProbes/models/rtx3090.model.json
```

`EnergyTuner.h` holds the passes for any simple KTT kernel: a timing pass (the searcher's configurations, without
profiling), a counter pass (each once more with the counters the model needs) and, optionally, NVML's power of chosen
configurations. `EnergyModel.h` is the predictor (standard library and nlohmann::json, no KTT types in its interface).
`example/MinimalTuner.cpp` is the smallest program that uses both:

```cpp
EnergyModel model(argv[1]);
EnergyTuner energy(tuner);                                  // tuner: a ktt::Tuner with the kernel and its space
energy.AddKernel("saxpy", kernel, definition);
tuner.SetSearcher(kernel, std::make_unique<ktt::RandomSearcher>());
energy.TimeConfigurations("saxpy", 25);
std::vector<TunedConfiguration> rows = energy.CollectCounters(model.Counters());
// per row: model.Predict(row.counters, row.kernelS, row.temperatureC, row.smClockMHz, true, row.kernel)
const EnergyRecommendation choice = model.Recommend(predictions, EnergyObjective::Energy);
```

What a tuner should know:

- **Objectives**: energy, EDP, ED2P or time, optionally only among configurations at most x % slower than the
  fastest (`--max-slowdown`) or at most x % above the lowest energy (`--max-energy-increase`).
- **The energy-time trade-off.** Next to the choice, `--tune` and `--predict` print the Pareto front: the
  configurations that no other one beats in both time and predicted energy. Only the points the model tells apart
  are listed (each saves more than 2 sd of energy against the next faster one), with their time and energy against
  the fastest; the CSV column `pareto` marks them `step` and the other points of the front `front`. At the fixed clock
  the fronts are short: on AllMany2 1-6 points per kernel, and 3 of the 19 kernels have a step beyond the fastest
  configuration (syr2k: +0.5 % time for -18 % energy). All those steps were on the measured front.
- **Pruning the counter pass** (`--tune`, default on; `--no-prune` turns it off). The predicted energy is at least the
  baseline over the kernel's time, as no event has a negative price. The counter pass goes fastest first and leaves
  out a configuration whose objective is, from its KTT time alone, more than a margin above the best predicted so far.
  The margin (23.6 % for this model) is what the model's error could hide, so a pruned configuration can be neither
  the choice nor a contender (`ContenderMargin`, `CounterPruning` in `EnergyTuner.h`). KTT's time is taken as at most
  1.5 ms more and 15 % less than the kernel's own (on 1,135 recorded configurations of 23 kernels the kernel's time
  was never below 1.18 times this bound). On recorded runs the rule leaves out about a quarter of the configurations
  (none of kernels shorter than a few ms) and never the choice or a contender. A `--tune` of gemm, coulomb and atfconv
  (80 random configurations each, runs Prune1 / NoPrune1) left out 78 of 240 and took 197 s against 285 s without
  pruning; on the run without, the rule would have left out 81 of 228 and again never the choice or a contender. It is
  off with `--tune-measure all`, and with `--max-energy-increase` unless the objective is energy. A kernel's scale
  (`--tune-scale-configs`) then comes from the profiled configurations only.
- **Uncertainty and contenders.** The model's relative error of the dynamic energy differs between the configurations
  of one kernel with a standard deviation of 6.1 % (the model file stores it). Two configurations whose predictions
  are closer than 2 sd of their difference are *contenders*: the model's first choice stands, and the contenders are
  what to measure with NVML if the last percent matters (`--tune-measure contenders`). On the calibration run
  83 % of all pairs are told apart at 2 sd and 99.97 % of those are ordered right; the rest still in 82 %.
  A kernel can have many contenders (Bicg: 39 of 250 random configurations); `--measure-max N` (default 10; 0 = all)
  measures the choice and only the N - 1 best predicted contenders, plus the fastest configuration. On the random
  sweep of 2026-11-18 (8 kernels, 250 KTT-random configurations each) the measured best was the model's first choice
  in 5 kernels, among its 5 best in 7 and among its 10 best in all 8 (handoff/sweep_2026-11-18). Offline on the
  calibration runs and the sweep (2,620 configurations, 26 kernel runs, 0.7 % measurement noise), 10 gave the regret
  of measuring every contender (mean 0.05 %, max 0.9 %) with 5.4 measurements per kernel on average and 11 at most,
  instead of 8.7 and up to 42 (handoff/analysis_2026-11-28/OFFLINE_CHECKS.md). Measuring helps only while the
  measurements repeat better than the model predicts: with 2.4 % noise it made picks that were already right worse.
- **Short measurements** (default for `--tune-measure` since 2026-12-01). `nvmlDeviceGetPowerUsage` is a 1-s mean
  that the driver updates every 0.5 s, so a measurement takes 4 s. NVML's sample buffer has a sample every 20 ms
  (RTX 3090). With it, 1-s measurements of 140 configurations ordered every pair the 4-s ones tell apart by more than
  2 %, and picked the same best configurations (regret at most 0.43 %). They read 0.7 % lower because the GPU ran 1.6 K
  cooler ([docs/PROBES.md](docs/PROBES.md), "Short power measurements"). So `--tune-measure` reads the buffer for
  1000 ms per configuration where the GPU keeps one, and `nvmlDeviceGetPowerUsage` for 4000 ms where it does not.
  `--validate` keeps the usual reading and 4000 ms. `--power-reading usage|buffer` and `--validate-ms` override both.
- **Comparing different kernels** (two implementations of one task) is less certain, because the model's bias
  differs from kernel to kernel (sd 5.6 % over the nine kernels in the calibration run; -5 % for Transpose and Nbody
  to +13 % for Bicg). Give each prediction its kernel as the group;
  pairs from different groups are then compared with the wider sd. Better: `--tune-scale-configs N` (default 8
  when `--tune` has more than one kernel) measures N configurations per kernel, spread over its predicted energy, and
  scales the kernel's predictions by the mean of measured / predicted. Offline with model 68718ea4, 8 configurations
  cut the spread of the bias between kernels from 5.7 to 1.5 % on the calibration runs and the sweep, and from 15 to
  4.9 % on the held-out kernels (total MAPE 4.4 to 1.5 %); 5 configurations gave 2.7 and 7.4 %. The scale hardly
  changes the choice within a kernel.
- **Which baseline belongs in the energy** (`--accounting`): `awake` (default; kernels run back to back),
  `above-idle` (the GPU idles with a CUDA context between runs of the work) or `dynamic` (no baseline).
- **Power limit.** A configuration predicted above the GPU's power limit gets the limit times its time (the GPU lowers
  its clock to hold the limit), as in Antepara et al.'s P = min(TDP, ...). `--tune` takes NVML's limit, `--predict`,
  `energy_predictor.py` and `energy_breakdown.py` the model file's (350 W on the RTX 3090; `--power-limit W`, 0 = none).
  The breakdown then scales every part by the same factor, so the parts still add up. At the locked 1200 MHz only the
  heaviest DRAM mixes reach the limit. On an unlocked GPU the clock moves below the limit too, and the 1200 MHz energies
  per event are too low there (ValFree1: -22 % at the limit); one factor for the dynamic energy fitted there (x 1.49)
  halves the error but ranks no better than time, and there is no second unlocked run to test it on, so it is not used.
- **Inputs are checked.** Both predictors refuse a model of a newer version, an unknown event, a busy scale that is
  not a positive number, and counters the model needs but does not get (they would count as 0 and make a kernel look
  cheap); `--lenient` turns the last into a warning. A kernel that executes events no probe prices (texture fetches)
  gets a warning.
- **One GPU type per model.** `--tune` (and `energy_predictor.py --ktt` when the KTT output names the GPU) refuses a
  model calibrated on another GPU type; `--allow-uncalibrated-device` overrides it. Another card of the same type is
  checked with `check_model.py`.
- **Cost.** Timing and profiling take about 1.2 s per configuration, against about 5-10 s for a power measurement.

## Whole applications and opcodes

- **Whole applications** ([docs/APPLICATIONS.md](docs/APPLICATIONS.md)): `tools/app_energy.py` measures applications
  with NVML and predicts their energy from the kernel model (counters from Nsight Compute, times from Nsight Systems)
  plus what the GPU does without work. On this RTX 3090:
  - the GPU sleeps at 42 W even with a context;
  - it wakes at a process's first CUDA call;
  - it stays awake at about 103 W for up to 17.6 s without work, or about 3 s after the process exits.

  On eight Rodinia applications, none of them used for the model, the process energy is predicted within -4.9 to
  +4.6 % (mean 1.9 %), with the prediction passed through NVML's averaging as the measurement is (without that filter
  +1.0 to +10.8 %, mean 3.5 %). The same energies in Antepara et al.'s form (idle power plus energy per byte and per FLOP) miss
  by 24-61 %, because they lack the awake GPU's static power.
- **Opcodes within a pipe** ([docs/PROBES.md](docs/PROBES.md), "Opcodes within a pipe"): the optional `opcodes` probes
  price 19 SASS opcodes against their pipe (`tools/opcode_energy.py`, the section `opcode_table` of `models/rtx3090.model.json`).
  - Within a pipe opcodes differ by up to 2x: DADD and DMUL cost half the DFMA the fp64 price was fitted on, and F2F
    about a tenth.
  - Constant operands cut an FMA's energy to 0.43-0.46.
  - The table needs per-opcode counts, which only Nsight Compute has (not KTT's counter pass). It is an option of
    `app_energy.py score` (mean error 3.5 to 3.0 %; hotspot 6.3 to 3.0 %), not part of the model.
- **Broadcast shared loads** ([docs/PROBES.md](docs/PROBES.md), "Broadcast shared loads"): the optional `broadcast`
  probes let 2, 16 or 32 lanes read one shared word. Pairs cost as much as distinct words; 16 or 32 lanes per word
  cost about 17 % less than the model gives. No counter tells all cases apart, so they stay checks.
- **The operand reuse cache** ([docs/PROBES.md](docs/PROBES.md), "The operand reuse cache"): the optional `reuse`
  probes run FFMAs on the same values from a register per chain or from one shared register, which ptxas reads from
  the operand reuse cache. Caching one operand saves 15 % per FFMA (and issues 33 % faster); caching a second saves
  nothing more, so it is not a price per register read. Corrections for it made the GEMM scatter worse; no event.
- **Instruction coverage** ([docs/APPLICATIONS.md](docs/APPLICATIONS.md)): `app_energy.py score` prints the share of
  executed warp instructions a probe of their own measured (26-77 % on the Rodinia applications, 34-95 % with the opcode
  table), the share priced only through their pipe (mostly loop and index instructions), and the share in a pipe no
  probe exercises (texture, Hopper/Blackwell wgmma, tcgen05, TMA: 0 % here). Needs Nsight Compute's per-opcode counts.
- **lud's +11 %** ([docs/APPLICATIONS.md](docs/APPLICATIONS.md)) was mostly NVML, not the model. NVML holds each reading
  0.5 s on top of its 1 s window, so energy at the end of a process lands after the split at the exit. lud ends on its
  kernels at about 226 W, so it lost the most. Through the same filter lud is +2.0 %. Its input data, broadcast loads
  and temperature were ruled out on the way; its kernel on its own (`--validate diagnose`) is +9 % in dynamic energy.

## Limits

- **A model is valid at the clock it was calibrated at.** On a GPU that is not clock-locked and runs at its power
  limit, the clock moves from one configuration to the next and energy is close to the limit times the time: rank
  by time there (both predictors say so when most configurations ran at another clock). The model earns its place
  where the GPU is below its power limit and the clock is constant, which is where configurations of equal time
  differ in energy.
- **Other clocks** need `tools/add_clock.py` (see "Other clocks" above). Ranking inside a kernel holds even without it;
  absolute energies do not (the 1200 MHz model at 1800 MHz: -30 %). On the RTX 3090 the energy-optimal clock was about
  1350 MHz, not the 1200 MHz of the calibration.
- **Kernels unlike the calibration kernels.** The ranking inside a kernel holds (each of 23 kernels left out of the
  joint fit: regret at most 4.9 %, 99.8 % of the pairs over 5 % apart ordered right), but the kernels' biases spread
  with sd 10 %, and even with every kernel in the fit no choice of prices removes it. Open, as of 2026-12-01
  (handoff/one_model_2026-12-01, "Gap work"):
  - gesummv and atax1 (one matrix row per thread) are still low, gesummv most when few SMs work;
  - syrk is about 19 % high: its loads walk rows that stay in L1, which the L1 probes price right;
  - bicg is about 12 % high, more the faster it streams from DRAM;
  - the radix kernels are 9-12 % high on random keys.
  Measure a few configurations for a kernel's scale before comparing it with other kernels.
- **Data.** The probes run on random 32-bit words. Data with fewer toggling bits costs less to move (a DRAM load of
  zeros draws 22 % less), and an FMA with constant operands costs less than half; no counter sees data. This is a bias per kernel; it hardly changes the ranking of one
  kernel's configurations, which all move the same data.
- **Low activity.** Power is linear in the access rate only from about a quarter of a probe's full rate up; a linear
  model overestimates kernels that keep the GPU mostly idle.
- **Not priced:** texture fetches (KTT has no texture arguments), contended atomics, tensor-core shapes other than
  the one HMMA shape per architecture, constant loads with compile-time offsets. IMMA has a price of its own (36 % above
  HMMA on the RTX 3090); the optional `--only tensor` probes (DMMA, sparse HMMA, FP8) check how far the HMMA price
  carries; Hopper's WGMMA, Blackwell's `tcgen05` and
  tensor memory, TMA and distributed shared memory have counters but no probe ([docs/PROBES.md](docs/PROBES.md),
  "Newer architectures").
- **One model per GPU type.** The 3090's energies on the 2080 Ti rank as well but are about 9 % high (`check_model.py
  --other-gpu` scales them per part from one `--quick` run). On the 2080 Ti the scatter within a kernel is 8.4 % and the
  kernels' biases spread from -14 to +20 % (3090: -5 to +11 %).
- **Newer architectures** ([docs/PROBES.md](docs/PROBES.md), last section; handoff/NEWER_ARCHITECTURES*.md):
  - Rubin (cc 10.7) and later refuse KTT's CUPTI Profiling API: get the counters with `tools/ncu_counters.py`
    (`--ncu-pass`) from a KTT build without CUPTI profiling and NVML power usage (`premake5 gmake --outdir=BuildNoCupti
    --no-opencl`; KTT initialises the CUPTI profiler at start otherwise, which ncu does not allow).
  - B300 (cc 10.3): IMMA is a slow path (about 1/30 of FP8) and FP64 about 1/64; `--dry-run` lists the slow units.
    Never carry an IMMA or FP64 price over from B200. ptxas pads FP64 instructions with about 3.9 NOPs on sm_103,
    sm_110 and sm_12x; they count as "inst other" and travel with the FP64 instructions.
  - Blackwell workload power profiles change the power limit and the memory and L2 clocks: the model file records the
    profile it was calibrated under, and `--tune` and `check_model.py` warn on another.
  - Unified-memory chips have no DRAM counters: on GB10 the L2 fills from device memory stand in for DRAM reads (equal on
    the RTX 3090), DRAM writes have no stand-in; Thor has neither. Managed memory that lives on the host is not priced:
    the predictors warn when system memory exceeds 2 % of the L2 sectors and 5e7 sectors per second (KTT's counter
    pass itself shows 0.5-1.2e7 per second in every kernel).
  - The L1 read wavefront counter is `..._mem_lgds_cmd_read` on Hopper and Blackwell (an alias, untested on a GPU).
- **Phases.** The DRAM busy event takes a kernel at its average DRAM rate over its whole time; a kernel whose traffic
  comes in phases is priced a few percent high.
- Only NVIDIA (KTT's power measurement is NVML), Volta or newer for the sleep baseline, bare-metal Linux (NVML power
  readings are not reliable in WSL2 and many VMs).

## Files

| File | What it holds |
|---|---|
| `EnergyProbes.cpp`, `Options.*` | `main` and the command line (`--help` lists every option) |
| `ProbePlan.*` | The table of probe groups: what a probe run measures |
| `ProbeKernels.*`, `kernels/*.cu` | The probes as KTT kernels: sources, arguments, launcher, the row of a result |
| `ProbeRun.*`, `GpuSession.*`, `NvmlMonitor.*` | The run: order, sleep baselines, idle readings, NVML trace and clock lock |
| `Hardware.*` | Cache sizes from KTT and MT4G, the footprint of each memory level |
| `Rows.*`, `Analysis.*`, `Report.*` | Rows and their CSV, the baseline's temperature model, energies, fits, the energy table |
| `Validation.*`, `ValidationKernels.*` | `--validate`: the example kernels' tuning spaces, measured through `EnergyTuner` |
| `EnergyModel.*`, `EnergyTuner.*`, `Tune.*` | The predictor, the tuner's passes, and `--tune` / `--predict` |
| `CounterTable.*`, `tools/counters.json` | The CUPTI counters, one table for the program and the tools |
| `tools/energy_events.py` | The events and how they are counted from counters (shared by the fit and the predictor) |
| `tools/energy_model.py`, `tools/build_model.py` | The fit and its scores (at the model's clock; `--bootstrap N`); the model file |
| `tools/fit_busy.py` | The DRAM busy event's scale on this GPU (a scan of the probe fit) |
| `tools/add_clock.py` | Another SM clock for a model file, from a 17-minute probe run at that clock |
| `tools/energy_breakdown.py` | Predicted against measured power and energy per configuration of `--validate` runs, and where the energy goes (baseline, compute, issue, L1/shared, L2, DRAM) |
| `tools/energy_predictor.py` | Energy and recommendation from counters and time (also from a KTT output JSON) |
| `tools/check_run.py`, `tools/check_model.py`, `tools/check_sass.py` | Checks of a probe run, of a model on a GPU, of the probes' machine code |
| `tools/check_chip_metrics.py` | The counter table against a chip's metric list (`ncu --query-metrics --chip`), before the first run on it |
| `tools/ncu_counters.py` | The counter run with Nsight Compute instead of KTT's CUPTI profiling (`--ncu-pass`; Rubin and later) |
| `tools/app_energy.py`, `apps/` | Whole applications: the application probes (`AppProbes.cu`), the Rodinia build (`build_rodinia.sh`, `device_select.cpp`, `make_inputs.py`, `rodinia.json`), measurement, profiling and prediction ([docs/APPLICATIONS.md](docs/APPLICATIONS.md)) |
| `tools/opcode_energy.py` | Energy per SASS opcode from the optional opcode probes, against the model's pipe prices |
| `models/` | The RTX 3090 and RTX 2080 Ti models (1200 MHz) and the MT4G files they were calibrated with; for the RTX 3090 also the application model (`.app.json`) and the opcode table (`.opcodes.json`) |
| `tests/` | `python3 -m pytest Examples/EnergyProbes/tests -q` from the KTT root: no GPU, a few seconds |

**Checking a change.** For the kernels, `python3 tools/check_sass.py --against <kernels/ before the change>` must
report identical SASS, or the measured numbers no longer describe the code. For the analysis, `--analyze` of an
earlier run before and after the change shows every number that moved.
