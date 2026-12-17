#include <catch.hpp>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Ktt.h>

#include <Energy/ProgramEnergyOptimizer.h>

namespace
{

std::string ResolveRepoFile(const std::string& repoRelative)
{
    const std::vector<std::string> prefixes = {"", "../", "../../", "../../../", "../../../../"};
    for (const auto& prefix : prefixes)
    {
        const std::string candidate = prefix + repoRelative;
        std::ifstream input(candidate);
        if (input.good())
        {
            return candidate;
        }
    }
    return repoRelative;
}

class MockHardwareController final : public ktt::HardwareController
{
public:
    explicit MockHardwareController(const bool clockLock = true, const bool memClockLock = false,
        const bool powerLimit = false) :
        m_ClockLock(clockLock),
        m_MemClockLock(memClockLock),
        m_PowerLimit(powerLimit),
        m_Name("MockHardwareController")
    {
        m_Current.freeClock = true;
    }

    void Apply(const ktt::HardwareOperatingPoint& point) override
    {
        appliedPoints.push_back(point);
        m_Current = point;
    }

    void Reset() override
    {
        ++resetCount;
        m_Current = ktt::HardwareOperatingPoint{};
        m_Current.freeClock = true;
    }

    ktt::HardwareOperatingPoint GetCurrentOperatingPoint() const override { return m_Current; }
    bool SupportsClockLock() const override { return m_ClockLock; }
    bool SupportsMemoryClockLock() const override { return m_MemClockLock; }
    bool SupportsPowerLimit() const override { return m_PowerLimit; }
    const std::string& GetName() const override { return m_Name; }

    std::vector<ktt::HardwareOperatingPoint> appliedPoints;
    size_t resetCount = 0;

private:
    bool m_ClockLock;
    bool m_MemClockLock;
    bool m_PowerLimit;
    std::string m_Name;
    ktt::HardwareOperatingPoint m_Current;
};

ktt::ProgramKernelCandidate MakeCandidate(const ktt::KernelId id, const double timeS, const double energyJ,
    const double sdJ = 0.05, const ktt::HardwareOperatingPoint& op = {}, const std::string& tag = "")
{
    ktt::ProgramKernelCandidate c;
    c.kernelId = id;
    if (!tag.empty())
    {
        c.configuration = ktt::KernelConfiguration({ktt::ParameterPair(tag, uint64_t(1))});
    }
    c.operatingPoint = op;
    c.prediction.kernelS = timeS;
    c.prediction.energyJ = energyJ;
    c.prediction.dynamicJ = energyJ * 0.5;
    c.prediction.baselineJ = energyJ * 0.5;
    c.prediction.sdJ = sdJ;
    c.prediction.dynamicSdJ = sdJ;
    return c;
}

} // namespace

TEST_CASE("OperatingPointGuard resets on normal exit and exception throw", "[ProgramEnergy]")
{
    MockHardwareController mock;
    ktt::HardwareOperatingPoint pt;
    pt.smClockMHz = 1500.0;

    {
        ktt::OperatingPointGuard guard(&mock);
        REQUIRE_FALSE(guard.IsDirty());
        guard.Apply(pt);
        REQUIRE(guard.IsDirty());
        REQUIRE(mock.appliedPoints.size() == 1);
        REQUIRE(mock.resetCount == 0);
    }
    REQUIRE(mock.resetCount == 1);

    try
    {
        ktt::OperatingPointGuard guard(&mock);
        guard.Apply(pt);
        throw std::runtime_error("simulated failure mid-sweep");
    }
    catch (const std::runtime_error&)
    {
    }
    REQUIRE(mock.resetCount == 2);
}

TEST_CASE("ComposeProgram uses exact DP to preserve non-convex knees and falls back for large K", "[ProgramEnergy]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));
    REQUIRE(model.IsValid());

    SECTION("K = 2 exact DP captures non-convex discrete knee missed by convex hull")
    {
        // Kernel 0 has non-convex knee (1.5, 8.6) above chord (1,10)-(2,6)
        ktt::ProgramKernelInput k0;
        k0.kernelId = 0;
        k0.weight = 1.0;
        k0.candidates = {
            MakeCandidate(0, 1.0, 10.0, 0.02),
            MakeCandidate(0, 1.5, 8.6, 0.02),
            MakeCandidate(0, 2.0, 6.0, 0.02)
        };

        ktt::ProgramKernelInput k1;
        k1.kernelId = 1;
        k1.weight = 1.0;
        k1.candidates = {
            MakeCandidate(1, 1.0, 5.0, 0.02),
            MakeCandidate(1, 2.0, 3.0, 0.02)
        };

        ktt::EnergyTuningParameters params;
        params.clockScope = ktt::ClockScope::PerKernel;
        params.policy = ktt::EnergyTradeoffPolicy::BoundedSlowdown(0.30, 2.0); // <= 2.60 s -> picks (2.5, 13.6)

        bool usedDp = false;
        const auto res = ktt::ProgramEnergyOptimizer::ComposeProgram(model, {k0, k1}, params, &usedDp);
        REQUIRE(usedDp);
        REQUIRE(res.choices.size() == 2);
        REQUIRE(res.totalTimeS == Approx(2.5));
        REQUIRE(res.totalEnergyJ == Approx(13.6));

        bool foundNonConvex = false;
        for (const auto& pt : res.paretoFront)
        {
            if (std::abs(pt.durationS - 2.5) < 1e-9 && std::abs(pt.energyJ - 13.6) < 1e-9)
            {
                foundNonConvex = true;
            }
        }
        REQUIRE(foundNonConvex);
    }

    SECTION("K = 3 exact DP with BoundedSlowdown selects non-convex intermediate")
    {
        ktt::ProgramKernelInput k0{0, 1.0, {
            MakeCandidate(0, 1.0, 10.0, 0.01),
            MakeCandidate(0, 1.5, 8.6, 0.01),
            MakeCandidate(0, 2.0, 6.0, 0.01)
        }};
        ktt::ProgramKernelInput k1{1, 1.0, {
            MakeCandidate(1, 1.0, 5.0, 0.01),
            MakeCandidate(1, 2.0, 4.9, 0.01)
        }};
        ktt::ProgramKernelInput k2{2, 2.0, {
            MakeCandidate(2, 0.5, 2.0, 0.01)
        }};

        // Fastest time = 1.0 + 1.0 + 2*0.5 = 3.0s; +20% allows 3.6s -> captures (3.5s, 17.6J)
        ktt::EnergyTuningParameters params;
        params.clockScope = ktt::ClockScope::PerKernel;
        params.policy = ktt::EnergyTradeoffPolicy::BoundedSlowdown(0.20, 2.0);

        bool usedDp = false;
        const auto res = ktt::ProgramEnergyOptimizer::ComposeProgram(model, {k0, k1, k2}, params, &usedDp);
        REQUIRE(usedDp);
        REQUIRE(res.totalTimeS == Approx(3.5));
        REQUIRE(res.totalEnergyJ == Approx(17.6));
    }

    SECTION("K = 9 triggers convex lower hull fallback cleanly")
    {
        std::vector<ktt::ProgramKernelInput> large;
        for (ktt::KernelId k = 0; k < 9; ++k)
        {
            large.push_back({k, 1.0, {
                MakeCandidate(k, 1.0, 10.0, 0.02),
                MakeCandidate(k, 1.4, 7.5, 0.02),
                MakeCandidate(k, 2.0, 5.5, 0.02)
            }});
        }

        ktt::EnergyTuningParameters params;
        params.clockScope = ktt::ClockScope::PerKernel;
        params.policy = ktt::EnergyTradeoffPolicy::MinEnergy();

        bool usedDp = true;
        const auto res = ktt::ProgramEnergyOptimizer::ComposeProgram(model, large, params, &usedDp);
        REQUIRE_FALSE(usedDp);
        REQUIRE(res.choices.size() == 9);
        REQUIRE(res.totalEnergyJ == Approx(9.0 * 5.5));
        REQUIRE(res.paretoFront.size() >= 3);
        REQUIRE(!res.paretoSteps.empty());
        for (size_t i = 1; i < res.paretoFront.size(); ++i)
        {
            REQUIRE(res.paretoFront[i].durationS >= res.paretoFront[i - 1].durationS);
            REQUIRE(res.paretoFront[i].energyJ < res.paretoFront[i - 1].energyJ);
        }
    }
}

TEST_CASE("ClockScope::Program vs ClockScope::PerKernel across 3 kernels and 2 clocks", "[ProgramEnergy]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json"));

    ktt::HardwareOperatingPoint opSlow;
    opSlow.smClockMHz = 1200.0;
    ktt::HardwareOperatingPoint opFast;
    opFast.smClockMHz = 1800.0;

    // Kernel 0 prefers 1200 MHz (memory-bound); Kernel 1 & 2 prefer 1800 MHz (compute-bound)
    std::vector<ktt::ProgramKernelInput> inputs = {
        {0, 1.0, {MakeCandidate(0, 1.05, 4.0, 0.02, opSlow), MakeCandidate(0, 1.00, 8.0, 0.02, opFast)}},
        {1, 1.0, {MakeCandidate(1, 2.00, 9.0, 0.02, opSlow), MakeCandidate(1, 1.00, 5.0, 0.02, opFast)}},
        {2, 1.0, {MakeCandidate(2, 2.00, 9.0, 0.02, opSlow), MakeCandidate(2, 1.00, 5.0, 0.02, opFast)}}
    };

    ktt::EnergyTuningParameters progParams;
    progParams.clockScope = ktt::ClockScope::Program;
    progParams.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    const auto resProg = ktt::ProgramEnergyOptimizer::ComposeProgram(model, inputs, progParams);
    REQUIRE(resProg.choices.size() == 3);
    REQUIRE(resProg.choices[0].operatingPoint == resProg.choices[1].operatingPoint);
    REQUIRE(resProg.choices[1].operatingPoint == resProg.choices[2].operatingPoint);
    REQUIRE(resProg.totalEnergyJ == Approx(18.0));

    ktt::EnergyTuningParameters perKernelParams;
    perKernelParams.clockScope = ktt::ClockScope::PerKernel;
    perKernelParams.policy = ktt::EnergyTradeoffPolicy::MinEnergy();
    const auto resPer = ktt::ProgramEnergyOptimizer::ComposeProgram(model, inputs, perKernelParams);
    REQUIRE(resPer.totalEnergyJ == Approx(14.0));
    REQUIRE(resPer.totalEnergyJ < resProg.totalEnergyJ);
    REQUIRE(resPer.choices[0].operatingPoint == opSlow);
    REQUIRE(resPer.choices[1].operatingPoint == opFast);
}

TEST_CASE("NvidiaSmiHardwareController custom command templates and error handling", "[ProgramEnergy]")
{
    ktt::NvidiaSmiHardwareControllerOptions okOpts;
    okOpts.allowNvmlFallback = false;
    okOpts.clockLockCommand = "/bin/true";
    okOpts.clockResetCommand = "/bin/true";
    ktt::NvidiaSmiHardwareController okCtrl(okOpts);
    REQUIRE(okCtrl.SupportsClockLock());
    REQUIRE_FALSE(okCtrl.SupportsMemoryClockLock());

    ktt::HardwareOperatingPoint pt;
    pt.smClockMHz = 1200.0;
    REQUIRE_NOTHROW(okCtrl.Apply(pt));
    REQUIRE(okCtrl.GetCurrentOperatingPoint() == pt);
    REQUIRE_NOTHROW(okCtrl.Reset());
    REQUIRE(okCtrl.GetCurrentOperatingPoint().freeClock);

    ktt::NvidiaSmiHardwareControllerOptions failOpts;
    failOpts.allowNvmlFallback = false;
    failOpts.clockLockCommand = "/bin/false";
    ktt::NvidiaSmiHardwareController failCtrl(failOpts);
    REQUIRE_THROWS_AS(failCtrl.Apply(pt), ktt::KttException);
}

TEST_CASE("ComposeProgram excludes unverified clockPriced=false unless measured", "[ProgramEnergy]")
{
    const auto model = ktt::EnergyModel::LoadFromFile(ResolveRepoFile("Examples/EnergyProbes/models/rtx5050.model.json"));

    ktt::HardwareOperatingPoint op1800;
    op1800.smClockMHz = 1800.0;
    ktt::HardwareOperatingPoint opFree;
    opFree.freeClock = true;

    auto candPriced = MakeCandidate(0, 1.0, 15.0, 0.05, op1800, "P");
    candPriced.prediction.clockPriced = true;

    auto candUnpriced = MakeCandidate(0, 0.7, 11.0, 0.05, opFree, "U");
    candUnpriced.prediction.clockPriced = false; // Unverified bogus extrapolated low energy

    ktt::EnergyTuningParameters params;
    params.clockScope = ktt::ClockScope::Program;
    params.policy = ktt::EnergyTradeoffPolicy::MinEnergy();

    // Unverified unpriced candidate must be excluded when priced candidate exists
    const auto resFiltered = ktt::ProgramEnergyOptimizer::ComposeProgram(
        model, {{0, 1.0, {candPriced, candUnpriced}}}, params);
    REQUIRE(resFiltered.choices.size() == 1);
    REQUIRE(resFiltered.choices[0].operatingPoint == op1800);
    REQUIRE(resFiltered.totalEnergyJ == Approx(15.0));

    // When measured via NVML, unpriced free-clock candidate can compete using its measured energy
    candUnpriced.measurement.powerW = 18.0;
    candUnpriced.measurement.durationS = 0.7;
    candUnpriced.measurement.wallS = 0.7;
    candUnpriced.measurement.energyJ = 12.6;
    const auto resMeasured = ktt::ProgramEnergyOptimizer::ComposeProgram(
        model, {{0, 1.0, {candPriced, candUnpriced}}}, params);
    REQUIRE(resMeasured.choices.size() == 1);
    REQUIRE(resMeasured.choices[0].operatingPoint == opFree);
    REQUIRE(resMeasured.totalEnergyJ == Approx(12.6));
}

#if defined(KTT_API_CUDA) && defined(KTT_PROFILING_CUPTI)

TEST_CASE("Live GPU 1 Tuner::TuneProgramEnergy sweeps clocks with single-clock CUPTI", "[ProgramEnergy][CUDA]")
{
    const std::string modelPath = ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json");

    ktt::Tuner tuner(0, 1, ktt::ComputeApi::CUDA);
    tuner.SetLoggingLevel(ktt::LoggingLevel::Warning);
    tuner.SetEnergyModel(modelPath);

    auto mockCtrl = std::make_shared<MockHardwareController>(true, false, false);
    tuner.SetHardwareController(mockCtrl);
    REQUIRE(tuner.GetHardwareController() == mockCtrl);

    const size_t n = 1u << 18;
    std::vector<float> a(n, 1.5f);
    std::vector<float> b(n, 2.5f);
    const ktt::ArgumentId argA = tuner.AddArgumentVector(a, ktt::ArgumentAccessType::ReadOnly,
        ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
    const ktt::ArgumentId argB = tuner.AddArgumentVector(b, ktt::ArgumentAccessType::ReadWrite,
        ktt::ArgumentMemoryLocation::Device, ktt::ArgumentManagementType::Framework, true);
    const ktt::ArgumentId argN = tuner.AddArgumentScalar(static_cast<int>(n));

    const std::string srcFma = R"(
extern "C" __global__ void progFma(const float* __restrict__ a, float* __restrict__ b, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        float x = a[idx];
        #pragma unroll UNROLL_K
        for (int i = 0; i < 32; ++i) { x = x * 1.0001f + 0.001f; }
        b[idx] = x;
    }
}
)";
    const std::string srcScale = R"(
extern "C" __global__ void progScale(const float* __restrict__ a, float* __restrict__ b, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        b[idx] = b[idx] * 0.5f + a[idx];
    }
}
)";

    const ktt::DimensionVector grid((n + 255) / 256 * 256);
    const ktt::DimensionVector block(256);

    const ktt::KernelDefinitionId d0 = tuner.AddKernelDefinition("progFma", srcFma, grid, block);
    tuner.SetArguments(d0, {argA, argB, argN});
    const ktt::KernelId k0 = tuner.CreateSimpleKernel("progFmaK", d0);
    tuner.AddParameter(k0, "UNROLL_K", std::vector<uint64_t>{1, 4});

    const ktt::KernelDefinitionId d1 = tuner.AddKernelDefinition("progScale", srcScale, grid, block);
    tuner.SetArguments(d1, {argA, argB, argN});
    const ktt::KernelId k1 = tuner.CreateSimpleKernel("progScaleK", d1);
    tuner.AddParameter(k1, "DUMMY_S", std::vector<uint64_t>{1});

    std::vector<ktt::ProgramKernelSpec> specs = {
        {k0, {}, 1.0, std::nullopt},
        {k1, {}, 2.0, std::nullopt}
    };

    ktt::EnergyTuningParameters params;
    params.policy = ktt::EnergyTradeoffPolicy::MinEdp();
    params.clockScope = ktt::ClockScope::PerKernel;
    params.hardwareSpace.smClocksMHz = {1200.0, 1500.0, 1800.0};
    params.strictModel = false;
    params.timedLaunches = 2;

    const auto progRes = tuner.TuneProgramEnergy(specs, params);
    REQUIRE(progRes.choices.size() == 2);
    REQUIRE(progRes.choices[0].weight == Approx(1.0));
    REQUIRE(progRes.choices[1].weight == Approx(2.0));
    REQUIRE(progRes.totalEnergyJ > 0.0);
    REQUIRE(progRes.totalTimeS > 0.0);
    REQUIRE(!progRes.paretoFront.empty());
    REQUIRE(progRes.paretoFront.size() == progRes.paretoPortfolios.size());
    REQUIRE(mockCtrl->appliedPoints.size() >= 3);
    REQUIRE(mockCtrl->resetCount >= 1);
    REQUIRE(mockCtrl->GetCurrentOperatingPoint().freeClock);
}

#endif
