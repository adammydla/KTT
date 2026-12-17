// What a configuration's time or power will be, learned from the configurations measured so far (no KTT here). ModelSearcher uses
// it to choose what to time, EnergyTuner to choose what to profile. Header-only, so that EnergyTuner links alone.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

// Every parameter's values as ranks in 0..1 (numbers in their order, other text alphabetically): ranks[parameter][configuration],
// from each configuration's names and values. Parameters with one value are left out.
inline std::vector<std::vector<float>> ParameterRanks(
    const std::vector<std::vector<std::pair<std::string, std::string>>>& configurations)
{
    using Value = std::pair<double, std::string>;
    std::map<std::string, std::vector<Value>> columns;
    for (size_t c = 0; c < configurations.size(); ++c)
    {
        for (const auto& [name, text] : configurations[c])
        {
            char* end = nullptr;
            const double number = std::strtod(text.c_str(), &end);
            auto& column = columns[name];
            column.resize(configurations.size());
            column[c] = end != text.c_str() && *end == '\0' ? Value{number, ""} : Value{0.0, text};
        }
    }

    std::vector<std::vector<float>> ranks;
    for (const auto& [name, column] : columns)
    {
        const std::set<Value> distinct(column.cbegin(), column.cend());
        if (distinct.size() < 2)
        {
            continue;
        }
        std::map<Value, float> rank;
        for (const Value& value : distinct)
        {
            rank.emplace(value, static_cast<float>(rank.size()) / static_cast<float>(distinct.size() - 1));
        }
        ranks.emplace_back();
        for (const Value& value : column)
        {
            ranks.back().push_back(rank.at(value));
        }
    }
    return ranks;
}

// A Gaussian process on the logarithm of a positive quantity over a fixed set of candidates. Two configurations are alike when few
// parameters differ and their values are near: correlation exp(-distance / length), where a differing parameter adds 0.5 + 0.5 x
// the difference of its ranks. One observation costs candidates x observations operations.
class ConfigurationModel
{
public:
    static constexpr double Noise = 1e-4;      // variance of one reading, relative to the variance of the logarithms
    static constexpr double MinSpread = 0.02;  // the logarithms vary at least this much (standard deviation)
    // Observations worth learning from: more cost time and memory (their square) and hardly improve the choice. Skip the rest.
    static constexpr size_t MaxObservations = 1000;

    // cap: a value above the lowest one x cap counts as that, so that the model spends its effort on the low values
    ConfigurationModel(std::vector<std::vector<float>> ranks, const double length,
        const double cap = std::numeric_limits<double>::infinity()) :
        m_Ranks(std::move(ranks)),
        m_Length(length),
        m_LogCap(std::log(cap))
    {
        const size_t candidates = m_Ranks.empty() ? 0 : m_Ranks.front().size();
        m_Observed.assign(candidates, 0);
        m_Variance.assign(candidates, 1.0);
    }

    size_t Candidates() const { return m_Observed.size(); }
    size_t Observations() const { return m_Logs.size(); }
    bool IsObserved(const size_t candidate) const { return m_Observed[candidate] != 0; }

    // The candidate is done without being learned from: Next leaves it out.
    void Skip(const size_t candidate) { m_Observed[candidate] = 1; }

    // A value that is not positive or not finite is a failed configuration: it counts as the highest one (after the cap).
    void Add(const size_t candidate, const double value)
    {
        const size_t candidates = Candidates();
        std::vector<float> row(candidates, 0.0f);
        for (const auto& ranks : m_Ranks)
        {
            const float own = ranks[candidate];
            for (size_t c = 0; c < candidates; ++c)
            {
                row[c] += ranks[c] != own ? 0.5f + 0.5f * std::abs(ranks[c] - own) : 0.0f;
            }
        }
        for (float& r : row)
        {
            r = std::exp(-r / static_cast<float>(m_Length));
        }

        // the next row of the Cholesky factor, solved against the correlations with every candidate
        double diagonal = 1.0 + Noise;
        for (const std::vector<float>& other : m_Rows)
        {
            const float factor = other[candidate];
            diagonal -= static_cast<double>(factor) * factor;
            for (size_t c = 0; c < candidates; ++c)
            {
                row[c] -= factor * other[c];
            }
        }
        const double root = std::sqrt(std::max(diagonal, 1e-9));
        for (size_t c = 0; c < candidates; ++c)
        {
            row[c] = static_cast<float>(row[c] / root);
            m_Variance[c] = std::max(m_Variance[c] - static_cast<double>(row[c]) * row[c], 1e-12);
        }

        m_Rows.push_back(std::move(row));
        m_Roots.push_back(root);
        m_Logs.push_back(std::isfinite(value) && value > 0.0 ? std::log(value) : std::numeric_limits<double>::quiet_NaN());
        m_Order.push_back(candidate);
        m_Observed[candidate] = 1;
        m_Predictions.clear();
    }

    // Mean and standard deviation of the logarithm, for every candidate
    const std::vector<std::pair<double, double>>& Predict() const
    {
        if (!m_Predictions.empty())
        {
            return m_Predictions;
        }

        // the observations as the model sees them, centred and scaled
        double lowest = std::numeric_limits<double>::infinity();
        double highest = -std::numeric_limits<double>::infinity();
        for (const double value : m_Logs)
        {
            lowest = std::fmin(lowest, value);
            highest = std::fmax(highest, value);
        }
        highest = std::isfinite(lowest) ? std::min(highest, lowest + m_LogCap) : 0.0;
        std::vector<double> values;
        for (const double value : m_Logs)
        {
            values.push_back(std::isnan(value) ? highest : std::min(value, highest));
        }
        const double count = static_cast<double>(std::max<size_t>(values.size(), 1));
        const double centre = std::accumulate(values.cbegin(), values.cend(), 0.0) / count;
        double squares = 0.0;
        for (const double value : values)
        {
            squares += (value - centre) * (value - centre);
        }
        const double spread = std::max(std::sqrt(squares / count), MinSpread);

        std::vector<float> mean(Candidates(), 0.0f);
        std::vector<double> solved;
        for (size_t i = 0; i < values.size(); ++i)
        {
            double value = (values[i] - centre) / spread;
            for (size_t j = 0; j < i; ++j)
            {
                value -= m_Rows[j][m_Order[i]] * solved[j];
            }
            solved.push_back(value / m_Roots[i]);
            const float factor = static_cast<float>(solved.back());
            for (size_t c = 0; c < mean.size(); ++c)
            {
                mean[c] += factor * m_Rows[i][c];
            }
        }

        for (size_t c = 0; c < mean.size(); ++c)
        {
            m_Predictions.emplace_back(centre + spread * mean[c], spread * std::sqrt(m_Variance[c]));
        }
        return m_Predictions;
    }

    // The candidate not observed yet with the largest expected improvement of logarithm + offset[candidate] on the lowest one so
    // far (no offsets: of the logarithm). One with an offset that is not finite is left out. Candidates() if none is left.
    // beyond: only the part of an improvement beyond this much counts. Candidates the model knows little about then come first.
    size_t Next(const std::vector<double>& offset = {}, const double beyond = 0.0) const
    {
        const auto at = [&offset](const size_t c) { return offset.empty() ? 0.0 : offset[c]; };
        double lowest = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < m_Logs.size(); ++i)
        {
            lowest = std::fmin(lowest, m_Logs[i] + at(m_Order[i]));
        }
        lowest = std::isfinite(lowest) ? lowest - beyond : 0.0;

        const auto& predictions = Predict();
        size_t best = Candidates();
        double most = -1.0;
        for (size_t c = 0; c < Candidates(); ++c)
        {
            if (m_Observed[c] != 0 || !std::isfinite(at(c)))
            {
                continue;
            }
            const double gain = lowest - predictions[c].first - at(c);
            const double sd = predictions[c].second;
            const double z = gain / sd;
            const double expected = gain * 0.5 * std::erfc(-z / std::sqrt(2.0)) + sd * std::exp(-0.5 * z * z) / std::sqrt(2.0 * Pi);
            if (expected > most)
            {
                most = expected;
                best = c;
            }
        }
        return best;
    }

private:
    static constexpr double Pi = 3.14159265358979323846;

    std::vector<std::vector<float>> m_Ranks;
    double m_Length;
    double m_LogCap;
    std::vector<uint8_t> m_Observed;
    std::vector<double> m_Logs;    // the observations (NaN: failed), and which candidate each was
    std::vector<size_t> m_Order;
    std::vector<std::vector<float>> m_Rows;  // the factor, solved against the correlations with every candidate; its diagonal
    std::vector<double> m_Roots;
    std::vector<double> m_Variance;
    mutable std::vector<std::pair<double, double>> m_Predictions;  // of the last observations; empty: to be computed
};
