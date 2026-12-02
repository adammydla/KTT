#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>

#include "Common.h"

std::string ClockMismatch(const std::string& domain, const double expectedMHz, const double observedMHz,
    const std::vector<double>& supportedMHz, const double fallbackStepMHz)
{
    if (std::isnan(expectedMHz) || std::isnan(observedMHz) || expectedMHz <= 0.0)
    {
        return "";
    }

    double step = fallbackStepMHz;
    std::vector<double> clocks = supportedMHz;
    std::sort(clocks.begin(), clocks.end());
    clocks.erase(std::unique(clocks.begin(), clocks.end()), clocks.end());

    if (clocks.size() >= 2)
    {
        const auto nearest = std::min_element(clocks.cbegin(), clocks.cend(),
            [expectedMHz](const double a, const double b) { return std::abs(a - expectedMHz) < std::abs(b - expectedMHz); });
        step = std::numeric_limits<double>::infinity();

        if (nearest != clocks.cbegin())
        {
            step = std::min(step, *nearest - *(nearest - 1));
        }

        if (nearest + 1 != clocks.cend())
        {
            step = std::min(step, *(nearest + 1) - *nearest);
        }
    }

    // Half a megahertz more for NVML's rounding of the reported clock.
    if (std::abs(observedMHz - expectedMHz) <= step + 0.5)
    {
        return "";
    }

    std::ostringstream text;
    text << "WARNING: the " << domain << " clock ran at " << Fixed(observedMHz, 0) << " MHz under load, not at the expected "
         << Fixed(expectedMHz, 0) << " MHz (more than one clock step of " << Fixed(step, 0) << " MHz). The GPU may not "
         << "apply this clock setting; the rows are labelled with the clock they ran at.";
    return text.str();
}

std::string OperationName(const uint64_t loadOp)
{
    switch (loadOp)
    {
    case LoadDefault: return "ld";
    case LoadBypass: return "ld.cg";
    case LoadNone: return "no-load";
    case StoreDefault: return "st";
    case AtomicRed: return "red";
    case AtomicAdd: return "atom";
    default: return "?";
    }
}

std::string ComputeName(const uint64_t computeOp)
{
    const std::vector<std::string> names = {"loop", "ffma", "dfma", "imad", "hfma2", "hmma", "mufu", "ffma-static",
        "ffma-indexed", "ffma3", "shfl", "bar", "ffma-loop", "imma", "dmma", "hmma-sparse", "qmma-fp8", "opcode"};
    return computeOp < names.size() ? names[computeOp] : "?";
}

std::string OpcodeName(const uint64_t opcode)
{
    const std::vector<std::string> names = {"?", "fadd", "fmul", "ffma-rr", "dadd", "dmul", "dfma-rr", "iadd3", "lop3", "shf",
        "mufu-ex2", "mufu-lg2", "mufu-sin", "mufu-rcp", "mufu-sqrt", "mufu-tanh", "i2f", "f2i", "popc", "f2f", "ffma-same",
        "ffma-reuse1", "ffma-reuse2"};
    return opcode < names.size() ? names[opcode] : "?";
}

bool IsPowerOfTwo(const uint64_t value)
{
    return value != 0 && (value & (value - 1)) == 0;
}

uint64_t FloorPowerOfTwo(const uint64_t value)
{
    uint64_t result = 1;

    while (result * 2 <= value)
    {
        result *= 2;
    }

    return result;
}

uint64_t CeilPowerOfTwo(const uint64_t value)
{
    uint64_t result = 1;

    while (result < value)
    {
        result *= 2;
    }

    return result;
}

std::string FormatBytes(const uint64_t bytes)
{
    for (const auto& [unit, name] : {std::pair{GiB, " GiB"}, std::pair{MiB, " MiB"}, std::pair{KiB, " KiB"}})
    {
        if (bytes >= unit && bytes % unit == 0)
        {
            return std::to_string(bytes / unit) + name;
        }
    }

    return std::to_string(bytes) + " B";
}

std::string Fixed(const double value, const int precision)
{
    if (std::isnan(value))
    {
        return "-";
    }

    std::ostringstream stream;
    stream << std::fixed << std::setprecision(precision) << value;
    return stream.str();
}

std::string CsvValue(const double value, const int precision)
{
    if (std::isnan(value))
    {
        return "";
    }

    std::ostringstream stream;
    stream << std::setprecision(precision) << value;
    return stream.str();
}

std::string CsvText(std::string text)
{
    std::replace_if(text.begin(), text.end(), [](const char c) { return c == ',' || c == '\n' || c == '\r'; }, ' ');
    return text;
}

void AppendNote(std::string& note, const std::string& text)
{
    note += (note.empty() ? "" : "; ") + text;
}

std::string SignedPercent(const double fraction)
{
    return (fraction > 0.0 ? "+" : "") + Fixed(fraction * 100.0, 1) + "%";
}

std::string JoinList(const std::vector<uint64_t>& values, const std::string& separator)
{
    std::string result;

    for (const uint64_t value : values)
    {
        result += (result.empty() ? "" : separator) + std::to_string(value);
    }

    return result;
}

bool PowerSettled(const std::vector<double>& timesS, const std::vector<double>& powersW, const std::vector<double>& energiesJ,
    const double warmupS, const double tailS, const double maxRelative, const bool useEnergy)
{
    if (timesS.size() < 2 || timesS.size() != powersW.size() || timesS.back() < warmupS + tailS)
    {
        return false;
    }

    const double end = timesS.back();
    const double begin = end - tailS;
    const size_t bins = std::max<size_t>(static_cast<size_t>(tailS), 2);
    const double width = tailS / static_cast<double>(bins);
    std::vector<double> sums(bins, 0.0);
    std::vector<size_t> counts(bins, 0);

    for (size_t i = 0; i < timesS.size(); ++i)
    {
        if (timesS[i] < begin || std::isnan(powersW[i]))
        {
            continue;
        }

        const size_t bin = std::min(static_cast<size_t>((timesS[i] - begin) / width), bins - 1);
        sums[bin] += powersW[i];
        ++counts[bin];
    }

    std::vector<double> means;

    for (size_t b = 0; b < bins; ++b)
    {
        if (counts[b] == 0)
        {
            return false; // a gap in the samples: not judged settled
        }

        means.push_back(sums[b] / static_cast<double>(counts[b]));
    }

    double mean = 0.0;

    for (const double value : means)
    {
        mean += value / static_cast<double>(means.size());
    }

    double variance = 0.0;

    for (const double value : means)
    {
        variance += (value - mean) * (value - mean) / static_cast<double>(means.size() - 1);
    }

    const double sem = std::sqrt(variance / static_cast<double>(means.size()));
    double first = 0.0;
    double second = 0.0;

    // The two halves: by the energy counter (average power over each) where it is there, else by the bin means.
    const auto energyAt = [&](const double t)
    {
        const auto it = std::lower_bound(timesS.cbegin(), timesS.cend(), t);
        const size_t i = static_cast<size_t>(std::min<std::ptrdiff_t>(it - timesS.cbegin(),
            static_cast<std::ptrdiff_t>(timesS.size()) - 1));
        return std::make_pair(timesS[i], energiesJ.size() == timesS.size() ? energiesJ[i] : NaN);
    };
    const auto [t0, e0] = energyAt(begin);
    const auto [t1, e1] = energyAt(begin + tailS / 2.0);
    const auto [t2, e2] = energyAt(end);

    if (useEnergy && !std::isnan(e0) && !std::isnan(e1) && !std::isnan(e2) && t1 > t0 && t2 > t1)
    {
        first = (e1 - e0) / (t1 - t0);
        second = (e2 - e1) / (t2 - t1);
    }
    else
    {
        const size_t half = means.size() / 2;

        for (size_t b = 0; b < means.size(); ++b)
        {
            (b < half ? first : second) += means[b] / static_cast<double>(b < half ? half : means.size() - half);
        }
    }

    const double level = (first + second) / 2.0;
    return mean > 0.0 && level > 0.0 && std::abs(second - first) / level <= maxRelative && sem / mean <= maxRelative;
}

nlohmann::json ToJson(const double value)
{
    return std::isnan(value) ? nlohmann::json() : nlohmann::json(value);
}

uint32_t FloatBits(const float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

Line FitLine(const std::vector<std::pair<double, double>>& points)
{
    Line line;
    const double n = static_cast<double>(points.size());
    double meanX = 0.0;
    double meanY = 0.0;

    for (const auto& [x, y] : points)
    {
        meanX += x / n;
        meanY += y / n;
    }

    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;

    for (const auto& [x, y] : points)
    {
        sxx += (x - meanX) * (x - meanX);
        sxy += (x - meanX) * (y - meanY);
        syy += (y - meanY) * (y - meanY);
    }

    if (points.size() < 2 || sxx <= 0.0)
    {
        return line;
    }

    line.slope = sxy / sxx;
    line.intercept = meanY - line.slope * meanX;
    line.r2 = points.size() >= 3 && syy > 0.0 ? sxy * sxy / (sxx * syy) : NaN;
    return line;
}
