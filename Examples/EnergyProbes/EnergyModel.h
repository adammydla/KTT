// Energy of a kernel launch from its CUPTI counters and its time, with a model file (tools/build_model.py). This is the
// part a tuner uses; it needs no power measurement. It depends only on the standard library and nlohmann::json, so it can
// be copied into any KTT program:
//
//     EnergyModel model("rtx3090.model.json");
//     tuner.SetProfiling(true);
//     tuner.SetProfilingCounters(model.Counters());
//     ...
//     EnergyPrediction p = model.Predict(counters, kernelSeconds);        // counters: CUPTI name -> value of one launch
//     EnergyRecommendation r = model.Recommend(predictions, EnergyObjective::Energy);
//
// The events and their counting are the same as in tools/energy_events.py (tests/test_tools.py compares the two on a
// validation run), the predictions the same as tools/energy_predictor.py. See that file for what the uncertainty means.
#pragma once

#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <json.hpp>

using CounterValues = std::map<std::string, double>;

struct EnergyPrediction
{
    std::string label;      // the caller's (a configuration)
    double energyJ = 0.0;   // per launch: baseline over the kernel's time plus the dynamic energy
    double sdJ = 0.0;       // standard deviation of energyJ between configurations of one kernel
    double dynamicJ = 0.0;  // sum of the event counts times the model's energies
    double baselineJ = 0.0; // GPU awake at the model's clock without work, over the kernel's time
    double kernelS = 0.0;
    std::vector<std::pair<std::string, double>> events; // event counts, in the model's order
    std::vector<std::string> warnings;
    double dynamicSdJ = 0.0;    // the part of sdJ that is independent between configurations
    double baselineWeight = 1.0; // how the baseline's error enters energyJ (1, 0, or -1 at the limit under Dynamic)
    bool clamped = false;       // the power limit applied: energyJ is the limit times the time
    std::string group;          // the kernel: Recommend() compares predictions of different groups with a wider sd
    double unscaledDynamicJ = 0.0; // dynamicJ before the kernel's scale and the power limit (KernelScale reads it)
    double pricedClockMHz = std::numeric_limits<double>::quiet_NaN(); // calibration or added clock it was priced at
    bool temperatureKnown = false; // PairSd adds the unknown-temperature part of the baseline sd only without it
};

// Which baseline goes into the energy (energy_predictor.py ACCOUNTINGS).
enum class EnergyAccounting
{
    Awake,     // the GPU awake at the model's clock over the kernel's time (kernels back to back)
    AboveIdle, // only what the kernel costs above an idle GPU with a CUDA context (work once per period)
    Dynamic    // no baseline
};

enum class EnergyObjective
{
    Energy, // J per launch
    Edp,    // J s
    Ed2p,   // J s^2
    Time    // s
};

struct EnergyRecommendation
{
    size_t index = 0;               // the configuration with the lowest predicted objective among the admissible ones
    std::vector<size_t> contenders; // the others that cannot be told apart from it, best first
    std::vector<double> values;     // the objective per configuration (NaN where not admissible)
};

class EnergyModel
{
public:
    // Throws std::runtime_error for a file that is not a model of a version this code knows.
    explicit EnergyModel(const std::string& file);

    const std::string& DeviceName() const { return m_Device; }
    double ClockMHz() const { return m_ClockMHz; } // the calibration clock
    // The workload power profiles the GPU enforced in the calibration (device "power_profiles"): null where the board did
    // not report them (all GPUs before Blackwell data-centre boards), else a list of names (ProfileMismatch()).
    const nlohmann::json& PowerProfiles() const { return m_PowerProfiles; }

    // Other SM clocks the file prices (tools/add_clock.py): one scale per clock domain (SM, L2, DRAM) on the calibration's
    // energies and the baseline measured at that clock. Predict() and BaselineW() price a launch at the clock it ran at:
    // the nearest of the calibration clock and the added ones if within 5 %, else the calibration clock (with a warning).
    std::vector<double> AddedClocksMHz() const;
    double PricedClockMHz(double smClockMHz) const; // NaN smClockMHz = the calibration clock
    double RelativeSd() const { return m_RelativeSd; }

    // The GPU's power limit (W; NVML reports it). A configuration whose predicted power is above it will not run at the
    // model's clock: the GPU lowers its clock to hold the limit, and the energy is then about the limit times the time.
    // Predict() takes that value and adds a warning. NaN (the default) = no limit known.
    void SetPowerLimitW(const double watts) { m_PowerLimitW = watts; }
    double PowerLimitW() const { return m_PowerLimitW; }
    // The power limit NVML reported on the calibration GPU (the model file's device), NaN if it has none. --predict
    // applies it unless --power-limit says otherwise; --tune takes NVML's limit of the GPU it runs on.
    double FilePowerLimitW() const { return m_FilePowerLimitW; }

    // Which baseline the energy includes, and the idle power for AboveIdle (NaN = the file's idle power with a context;
    // Predict() throws if neither is known).
    void SetAccounting(const EnergyAccounting accounting, const double idleW = std::numeric_limits<double>::quiet_NaN())
    {
        m_Accounting = accounting;
        m_IdleW = idleW;
    }
    EnergyAccounting Accounting() const { return m_Accounting; }
    double IdlePowerW() const; // the power AboveIdle subtracts

    // The CUPTI counters to collect: every counter the model needs, under all its names on other chips (KTT skips the
    // ones a GPU lacks).
    std::vector<std::string> Counters() const;

    // The counters the model needs that `counters` does not have.
    std::vector<std::string> MissingCounters(const CounterValues& counters) const;

    // Power of the GPU awake without work at the model's clock (or the added clock smClockMHz selects, PricedClockMHz);
    // temperatureC NaN = at the mean temperature of that clock's sleeps.
    double BaselineW(double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN()) const;

    // Event counts of one launch of kernelS seconds.
    std::vector<std::pair<std::string, double>> Events(const CounterValues& counters, double kernelS) const;

    // Energy of one launch. temperatureC and smClockMHz: NaN = unknown. With strict, counters the model needs and does not
    // find, and counter values that are not finite, throw std::runtime_error (missing ones would count as 0); without,
    // they become a warning. Negative values always count as 0 with a warning (CUPTI reports some). group: the kernel.
    EnergyPrediction Predict(const CounterValues& counters, double kernelS,
        double temperatureC = std::numeric_limits<double>::quiet_NaN(),
        double smClockMHz = std::numeric_limits<double>::quiet_NaN(), bool strict = true,
        const std::string& group = "") const;

    // The relative sd of the model's bias between kernels (the within-kernel sd if the file has none).
    double BetweenKernelsSd() const;

    // The sd of the baseline power (W): its fit and, at an unknown temperature, the temperature's effect.
    double BaselineSdW() const;

    // A kernel's measured scale: the mean of measured / predicted dynamic energy over at least `minimum` configurations
    // measured with NVML, from the predictions' unscaled dynamic energy (so a second call cannot compound a scale).
    // Sets it for the group with the number of measurements and returns it; NaN (nothing set) with fewer. Predict()
    // multiplies the group's dynamic energy by it, and against other kernels Recommend() widens the group's sd by what is
    // left of its bias: hypot(relative sd / sqrt(n), ScaleRunSd) instead of the spread of the bias between kernels.
    double KernelScale(const std::string& group, const std::vector<EnergyPrediction>& predictions,
        const std::vector<double>& measuredDynamicJ, size_t minimum = 3);

    // The repeatability of a measured energy between runs (2.4 % on the RTX 3090): part of a kernel scale's error.
    static constexpr double ScaleRunSd = 0.024;

    // Standard deviation of objective(a) - objective(b), objective = scale x energy (energy_predictor.py pair_sd).
    double PairSd(const EnergyPrediction& a, const EnergyPrediction& b, double scaleA = 1.0, double scaleB = 1.0) const;

    // The configuration to use. maxSlowdown: only configurations at most this fraction slower than the fastest (NaN = all);
    // maxEnergyIncrease: the same against the lowest predicted energy; both are taken against all configurations, and
    // std::runtime_error says what each left when no configuration meets both. z: configurations within z standard
    // deviations of the best are contenders (measure them if the difference matters).
    EnergyRecommendation Recommend(const std::vector<EnergyPrediction>& predictions,
        EnergyObjective objective = EnergyObjective::Energy, double z = 2.0,
        double maxSlowdown = std::numeric_limits<double>::quiet_NaN(),
        double maxEnergyIncrease = std::numeric_limits<double>::quiet_NaN()) const;

private:
    struct AddedClock
    {
        double mhz = 0.0;
        std::vector<std::pair<std::string, double>> energies; // as m_Energies, times the clock's domain scales
        double baselineW = 0.0;
        double baselineTemperatureC = 0.0;
        double baselineSlope = 0.0;
    };

    void Load(const nlohmann::json& root);
    const AddedClock* ClockFor(double smClockMHz) const; // null = the calibration clock
    double Value(const CounterValues& counters, const std::string& name) const; // NaN if absent, aliases resolved
    double Count(const CounterValues& counters, const std::string& name) const; // 0 if absent or negative
    double IndependentSd(const EnergyPrediction& prediction, const EnergyPrediction& other) const;

    std::string m_Device;
    nlohmann::json m_PowerProfiles;
    double m_ClockMHz = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::pair<std::string, double>> m_Energies; // pJ per event, in the file's order
    std::vector<std::string> m_Unpriced;                    // events no probe exercised
    std::vector<std::string> m_Required;
    std::vector<std::pair<std::string, std::string>> m_Groups; // optional counter group and the counter that shows it
    std::map<std::string, std::vector<std::string>> m_Aliases; // canonical name -> other names
    std::vector<std::string> m_LsuShared;
    std::vector<std::string> m_LsuGlobal;
    std::vector<AddedClock> m_Clocks;
    double m_BusyScaleGbs = 95.0;
    double m_BaselineW = 0.0;
    double m_BaselineTemperatureC = 0.0;
    double m_BaselineSlope = 0.0;
    double m_RelativeSd = 0.06;
    double m_BaselineSdW = 0.0;
    double m_UnknownTemperatureSdW = 0.0;
    double m_PowerLimitW = std::numeric_limits<double>::quiet_NaN();
    double m_FilePowerLimitW = std::numeric_limits<double>::quiet_NaN();
    double m_BetweenKernelsSd = std::numeric_limits<double>::quiet_NaN();
    std::map<std::string, std::pair<double, size_t>> m_KernelScales; // scale and number of measurements
    double m_ContextIdleW = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::string> m_Optional; // optional counters (lane counts, fp16 pipe, fma halves)
    std::string m_File;
    EnergyAccounting m_Accounting = EnergyAccounting::Awake;
    double m_IdleW = std::numeric_limits<double>::quiet_NaN();
};

// "awake", "above-idle" or "dynamic"; throws for another name.
EnergyAccounting AccountingOf(const std::string& name);

double ObjectiveValue(const EnergyPrediction& prediction, EnergyObjective objective);

// The factor an objective puts on the energy (1, the time, its square; 0 for time): the objective's sd is the energy's
// times it (energy_predictor.py objective_scale).
double ObjectiveScale(const EnergyPrediction& prediction, EnergyObjective objective);

// The configurations that no other one beats in both time and predicted energy, fastest first (energy_predictor.py
// pareto_front). Over all predictions given, also those a limit of Recommend() excludes: the front is the trade-off.
std::vector<size_t> ParetoFront(const std::vector<EnergyPrediction>& predictions);

// The points of the front that the model can tell apart: from the fastest, each next one saves more than z standard
// deviations (EnergyModel::PairSd) of energy against the last one kept (energy_predictor.py pareto_steps). The other
// points of the front save less than the model's error.
std::vector<size_t> ParetoSteps(const EnergyModel& model, const std::vector<EnergyPrediction>& predictions,
    const std::vector<size_t>& front, double z = 2.0);

// How far (relative) above the best objective value a configuration's value must be predicted to be sure it is neither
// the choice nor a contender of Recommend() at z within one kernel: the m with m = z (r + b) sqrt((1 + m)^2 + 1), where r
// is the relative sd of the dynamic energy and b the baseline's sd relative to the baseline power in the model's
// accounting (both bound a configuration's sd from above as a fraction of its energy). NaN when the accounting has no
// baseline (EnergyTuner's pruning then skips nothing).
double ContenderMargin(const EnergyModel& model, double z = 2.0);
