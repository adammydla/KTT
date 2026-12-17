#include <catch.hpp>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <Ktt.h>

namespace
{

std::string ResolveRepoFile(const std::string& repoRelative)
{
    const std::vector<std::string> prefixes = {
        "",
        "../",
        "../../",
        "../../../",
        "../../../../"
    };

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

ktt::CounterValues MakeSampleCounters(const ktt::EnergyModel& model)
{
    ktt::CounterValues counters;
    for (const auto& name : model.Counters())
    {
        counters[name] = 0.0;
    }
    counters["smsp__inst_executed.sum"] = 1.0e8;
    counters["smsp__inst_executed_pipe_fma.sum"] = 6.0e7;
    counters["smsp__inst_executed_pipe_alu.sum"] = 2.0e7;
    counters["smsp__inst_executed_pipe_lsu.sum"] = 2.0e7;
    counters["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"] = 4.0e6;
    counters["lts__t_sectors_srcunit_tex_op_read.sum"] = 3.0e6;
    counters["lts__t_sectors_srcunit_tex_op_write.sum"] = 1.0e6;
    counters["dram__sectors_read.sum"] = 1.5e6;
    counters["dram__sectors_write.sum"] = 5.0e5;
    counters["smsp__inst_executed_op_global_ld.sum"] = 1.2e7;
    counters["smsp__inst_executed_op_shared_ld.sum"] = 8.0e6;
    return counters;
}

void RequireClose(const double actual, const double expected, const double relTol = 1e-9)
{
    const double scale = std::max({std::abs(actual), std::abs(expected), 1.0});
    REQUIRE(std::abs(actual - expected) <= relTol * scale);
}

} // namespace

TEST_CASE("EnergyModel loading, copying, and Python parity", "EnergyModel")
{
    const std::string model3090Path = ResolveRepoFile("Examples/EnergyProbes/models/rtx3090.model.json");
    const std::string model2080Path = ResolveRepoFile("Examples/EnergyProbes/models/rtx2080ti.model.json");

    ktt::EnergyModel emptyModel;
    REQUIRE_FALSE(emptyModel.IsValid());
    REQUIRE_THROWS_AS(emptyModel.DeviceName(), ktt::KttException);

    ktt::EnergyModel m3090 = ktt::EnergyModel::LoadFromFile(model3090Path);
    REQUIRE(m3090.IsValid());
    REQUIRE(m3090.DeviceName().find("3090") != std::string::npos);

    std::ifstream rawInput(model3090Path);
    std::ostringstream buffer;
    buffer << rawInput.rdbuf();
    ktt::EnergyModel m3090FromString = ktt::EnergyModel::LoadFromJsonString(buffer.str(), "memory-3090");
    REQUIRE(m3090FromString.IsValid());
    REQUIRE(m3090FromString.DeviceName() == m3090.DeviceName());

    // Copy isolation check
    ktt::EnergyModel copy3090 = m3090;
    copy3090.SetPowerLimitW(200.0);
    REQUIRE(std::isnan(m3090.PowerLimitW()));
    RequireClose(copy3090.PowerLimitW(), 200.0);

    const ktt::CounterValues counters = MakeSampleCounters(m3090);

    SECTION("RTX 3090 predictions across calibration, added, interpolated, and memory clocks match Python")
    {
        const auto pCalib = m3090.Predict(counters, 0.020, 55.0, 1200.0, true, "kA");
        RequireClose(pCalib.energyJ, 2.28003634482585);
        RequireClose(pCalib.dynamicJ, 0.0361932596524339);
        RequireClose(pCalib.baselineJ, 2.24384308517341);
        RequireClose(pCalib.sdJ, 0.0176295607542046);
        RequireClose(pCalib.dynamicSdJ, 0.00182473624993813);
        RequireClose(pCalib.effectiveClockMHz, 1200.0);
        RequireClose(pCalib.pricedMemoryClockMHz, 9501.0);
        REQUIRE_FALSE(pCalib.clamped);

        const auto pAdded = m3090.Predict(counters, 0.020, 60.0, 1500.0, true, "kA");
        RequireClose(pAdded.energyJ, 2.25694639798822);
        RequireClose(pAdded.dynamicJ, 0.0391048055242212);
        RequireClose(pAdded.baselineJ, 2.217841592464);
        RequireClose(pAdded.sdJ, 0.0176688426712339);

        const auto pInterp = m3090.Predict(counters, 0.020, 58.0, 1400.0, true, "kA");
        RequireClose(pInterp.energyJ, 2.26996995451721);
        RequireClose(pInterp.dynamicJ, 0.0378510861238763);
        RequireClose(pInterp.baselineJ, 2.23211886839333);
        RequireClose(pInterp.sdJ, 0.0176541934301914);
        RequireClose(m3090.BaselineW(58.0, 1400.0), 111.605943419667);

        const auto pMem = m3090.Predict(counters, 0.020, 55.0, 1200.0, true, "kA", 5001.0);
        RequireClose(pMem.energyJ, 1.74000135504861);
        RequireClose(pMem.dynamicJ, 0.0346055603086051);
        RequireClose(pMem.baselineJ, 1.70539579474);
        RequireClose(pMem.sdJ, 0.0176398197127847);
        RequireClose(pMem.pricedMemoryClockMHz, 5001.0);
        RequireClose(m3090.BaselineW(55.0, 1200.0, 5001.0), 85.269789737);

        const auto pClamped = copy3090.Predict(counters, 0.0002, 60.0, 1500.0, true, "kA");
        REQUIRE(pClamped.clamped);
        RequireClose(pClamped.energyJ, 0.04);
        RequireClose(pClamped.dynamicJ, 0.01782158407536);
        RequireClose(pClamped.baselineJ, 0.02217841592464);
        RequireClose(pClamped.sdJ, 0.00084);
    }

    SECTION("RTX 2080 Ti model parity")
    {
        ktt::EnergyModel m2080 = ktt::EnergyModel::LoadFromFile(model2080Path);
        const auto c2080 = MakeSampleCounters(m2080);
        const auto p2080 = m2080.Predict(c2080, 0.025, 52.0, 900.0);
        RequireClose(p2080.energyJ, 1.67168752124297);
        RequireClose(p2080.dynamicJ, 0.0385294288804725);
        RequireClose(p2080.baselineJ, 1.6331580923625);
        RequireClose(p2080.sdJ, 0.0222885136131727);
        REQUIRE(p2080.clockPriced);

        const auto p2080Cal = m2080.Predict(c2080, 0.025, 52.0, 1200.0);
        RequireClose(p2080Cal.energyJ, 1.70550490831623);
        RequireClose(p2080Cal.dynamicJ, 0.0387902201132845);
        RequireClose(p2080Cal.baselineJ, 1.66671468820295);
        RequireClose(p2080Cal.sdJ, 0.0222832510738221);
        REQUIRE(p2080Cal.clockPriced);
    }

    SECTION("RTX 4060 Ti model parity and unpriced clock flag")
    {
        const std::string model4060Path = ResolveRepoFile("Examples/EnergyProbes/models/rtx4060ti.model.json");
        ktt::EnergyModel m4060 = ktt::EnergyModel::LoadFromFile(model4060Path);
        RequireClose(m4060.KernelCorrection(), 1.0);
        const auto c4060 = MakeSampleCounters(m4060);

        const auto p1200 = m4060.Predict(c4060, 0.020, 45.0, 1200.0, true, "kA");
        RequireClose(p1200.energyJ, 0.415128967049484);
        RequireClose(p1200.dynamicJ, 0.0349795395220275);
        RequireClose(p1200.baselineJ, 0.380149427527457);
        RequireClose(p1200.sdJ, 0.00422311328458433);
        RequireClose(p1200.effectiveClockMHz, 1200.0);
        REQUIRE(p1200.clockPriced);

        const auto p2400 = m4060.Predict(c4060, 0.020, 45.0, 2400.0, true, "kA");
        RequireClose(p2400.energyJ, 0.415128967049484);
        RequireClose(p2400.sdJ, 0.017992407623987);
        RequireClose(p2400.effectiveClockMHz, 2400.0);
        REQUIRE_FALSE(p2400.clockPriced);
    }

    SECTION("RTX 5050 model parity, kernel_correction, clock tolerance, and unpriced boost clock")
    {
        const std::string model5050Path = ResolveRepoFile("Examples/EnergyProbes/models/rtx5050.model.json");
        ktt::EnergyModel m5050 = ktt::EnergyModel::LoadFromFile(model5050Path);
        RequireClose(m5050.KernelCorrection(), 1.13923569905779);
        const auto c5050 = MakeSampleCounters(m5050);

        const auto p1792 = m5050.Predict(c5050, 0.020, 52.0, 1792.0, true, "kA");
        RequireClose(p1792.energyJ, 0.940521505799232);
        RequireClose(p1792.dynamicJ, 0.0128297670966384);
        RequireClose(p1792.baselineJ, 0.927691738702593);
        RequireClose(p1792.sdJ, 0.00239170849005688);
        RequireClose(p1792.effectiveClockMHz, 1792.0);
        REQUIRE(p1792.clockPriced);

        const auto p1800 = m5050.Predict(c5050, 0.020, 52.0, 1800.0, true, "kA");
        RequireClose(p1800.energyJ, 0.940521505799232);
        RequireClose(p1800.effectiveClockMHz, 1792.0);
        REQUIRE(p1800.clockPriced);

        const auto p1500 = m5050.Predict(c5050, 0.020, 52.0, 1500.0, true, "kA");
        RequireClose(p1500.energyJ, 0.914249623262138);
        RequireClose(p1500.dynamicJ, 0.00933667518613761);
        RequireClose(p1500.baselineJ, 0.904912948076);
        RequireClose(p1500.sdJ, 0.0029878173890404);
        RequireClose(p1500.effectiveClockMHz, 1492.0);
        REQUIRE(p1500.clockPriced);

        const auto p2850 = m5050.Predict(c5050, 0.020, 52.0, 2850.0, true, "kA");
        RequireClose(p2850.energyJ, 0.965642900076141);
        RequireClose(p2850.dynamicJ, 0.0139190776501414);
        RequireClose(p2850.baselineJ, 0.951723822426);
        RequireClose(p2850.sdJ, 0.00399080040043337);
        RequireClose(p2850.effectiveClockMHz, 2850.0);
        REQUIRE_FALSE(p2850.clockPriced);
    }

    SECTION("Invalid kernel_correction values throw KttException")
    {
        for (const std::string badVal : {"0", "-1.5", "true", "\"bad\""})
        {
            std::string jsonText = buffer.str();
            const size_t brace = jsonText.rfind('}');
            REQUIRE(brace != std::string::npos);
            jsonText.insert(brace, ",\"kernel_correction\":{\"divide_by\":" + badVal + "}");
            REQUIRE_THROWS_AS(ktt::EnergyModel::LoadFromJsonString(jsonText, "bad-kc"), ktt::KttException);
        }
    }

    SECTION("Accounting modes, PairSd, KernelScale, and ContenderMargin match Python")
    {
        ktt::EnergyModel m = m3090;
        const auto pa = m.Predict(counters, 0.020, 55.0, 1200.0, true, "kA");
        const auto pb = m.Predict(counters, 0.025, 55.0, 1500.0, true, "kA");
        const auto pc = m.Predict(counters, 0.022, 55.0, 1200.0, true, "kA");

        RequireClose(m.PairSd(pa, pc), 0.00165800328767699);
        RequireClose(m.PairSd(pa, pb), 0.0282352778402865);
        RequireClose(ktt::ContenderMargin(m, 2.0), 0.19238481459282);

        m.SetAccounting(ktt::EnergyAccounting::AboveIdle);
        const auto pAbove = m.Predict(counters, 0.020, 55.0, 1200.0, true, "kA");
        RequireClose(pAbove.energyJ, 0.282852263811792);
        RequireClose(pAbove.baselineJ, 0.246659004159358);

        m.SetAccounting(ktt::EnergyAccounting::Dynamic);
        const auto pDyn = m.Predict(counters, 0.020, 55.0, 1200.0, true, "kA");
        RequireClose(pDyn.baselineJ, 0.0);
        RequireClose(pDyn.energyJ, pDyn.dynamicJ);

        REQUIRE(ktt::EnergyAccountingFromString("awake") == ktt::EnergyAccounting::Awake);
        REQUIRE(ktt::EnergyAccountingFromString("above-idle") == ktt::EnergyAccounting::AboveIdle);
        REQUIRE(ktt::EnergyAccountingFromString("dynamic") == ktt::EnergyAccounting::Dynamic);
        REQUIRE_THROWS_AS(ktt::EnergyAccountingFromString("invalid"), ktt::KttException);
    }

    SECTION("PredictComputation, Recommend policies, and Pareto front/steps/contenders")
    {
        const std::vector<ktt::ComputationLaunch> launches = {
            {"init", 1.0, counters, 0.005, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()},
            {"step", 3.0, counters, 0.010, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()},
        };
        const auto comp = m3090.PredictComputation(launches, 0.042, 55.0, 1200.0, 10.0, true, "compA");
        RequireClose(comp.busyS, 0.035);
        RequireClose(comp.kernelS, 0.042);
        REQUIRE(comp.launchJ.size() == 2);
        REQUIRE(comp.energyJ > comp.dynamicJ);

        std::vector<ktt::EnergyPrediction> preds(4);
        preds[0].kernelS = 0.010; preds[0].energyJ = 3.00; preds[0].dynamicJ = 2.00; preds[0].sdJ = 0.05; preds[0].dynamicSdJ = 0.05;
        preds[1].kernelS = 0.011; preds[1].energyJ = 2.10; preds[1].dynamicJ = 1.10; preds[1].sdJ = 0.04; preds[1].dynamicSdJ = 0.04;
        preds[2].kernelS = 0.020; preds[2].energyJ = 1.50; preds[2].dynamicJ = 0.50; preds[2].sdJ = 0.03; preds[2].dynamicSdJ = 0.03;
        preds[3].kernelS = 0.015; preds[3].energyJ = 2.15; preds[3].dynamicJ = 1.15; preds[3].sdJ = 0.04; preds[3].dynamicSdJ = 0.04;

        const auto recEnergy = m3090.Recommend(preds, ktt::EnergyTradeoffPolicy::MinEnergy());
        REQUIRE(recEnergy.index == 2);

        const auto recTime = m3090.Recommend(preds, ktt::EnergyTradeoffPolicy::MinTime());
        REQUIRE(recTime.index == 0);

        const auto recSlow = m3090.Recommend(preds, ktt::EnergyTradeoffPolicy::BoundedSlowdown(0.15, 2.0));
        REQUIRE(recSlow.index == 1);

        const auto recEinc = m3090.Recommend(preds, ktt::EnergyTradeoffPolicy::BoundedEnergyIncrease(0.05, 0.0));
        REQUIRE(recEinc.index == 2);

        const auto front = ktt::ParetoFront(preds);
        REQUIRE(front == std::vector<size_t>{0, 1, 2});

        const auto steps = ktt::ParetoSteps(m3090, preds, front, 2.0);
        REQUIRE(steps == std::vector<size_t>{0, 1, 2});

        const auto contenders = ktt::ParetoContenders(m3090, preds, front, 2.0);
        REQUIRE(contenders == std::vector<size_t>{3});
    }

    SECTION("HardwareTuningSpace expansion and operating point labels")
    {
        ktt::HardwareTuningSpace space;
        space.smClocksMHz = {1200.0, 1500.0};
        space.memoryClocksMHz = {9501.0};
        space.includeFreeClock = true;

        const auto expanded = space.Expand();
        REQUIRE(expanded.size() == 3);
        REQUIRE(expanded[0].GetLabel() == "1200 MHz, mem 9501 MHz");
        REQUIRE(expanded[2].freeClock);
        REQUIRE(expanded[2].GetLabel() == "free SM clock, mem 9501 MHz");
    }
}
