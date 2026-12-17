/** @file ConfigurationModel.h
  * Internal Gaussian-process surrogate on log(duration) or log(power) over a fixed candidate set.
  */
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

namespace ktt
{

struct ParameterColumn
{
    std::vector<float> ranks;
    bool categorical = false;
};

struct ParameterEncoding
{
    size_t candidateCount = 0;
    std::vector<ParameterColumn> columns;
};

inline ParameterEncoding EncodeConfigurations(
    const std::vector<std::vector<std::pair<std::string, std::string>>>& configurations)
{
    struct ParsedValue
    {
        enum class Kind
        {
            Missing,
            Number,
            Text
        };

        Kind kind = Kind::Missing;
        double number = 0.0;
        std::string text;

        bool operator<(const ParsedValue& other) const
        {
            if (kind != other.kind)
            {
                return kind < other.kind;
            }
            if (kind == Kind::Number)
            {
                return number < other.number;
            }
            if (kind == Kind::Text)
            {
                return text < other.text;
            }
            return false;
        }
    };

    ParameterEncoding encoding;
    encoding.candidateCount = configurations.size();
    if (configurations.empty())
    {
        return encoding;
    }

    std::map<std::string, std::vector<ParsedValue>> columns;
    for (size_t c = 0; c < configurations.size(); ++c)
    {
        for (const auto& [name, text] : configurations[c])
        {
            char* end = nullptr;
            const double parsed = std::strtod(text.c_str(), &end);
            const bool isFiniteNumber = end != text.c_str() && *end == '\0' && std::isfinite(parsed);

            auto& column = columns[name];
            if (column.empty())
            {
                column.resize(configurations.size());
            }
            if (isFiniteNumber)
            {
                column[c] = ParsedValue{ParsedValue::Kind::Number, parsed == 0.0 ? 0.0 : parsed, ""};
            }
            else
            {
                column[c] = ParsedValue{ParsedValue::Kind::Text, 0.0, text};
            }
        }
    }

    for (const auto& [name, column] : columns)
    {
        (void)name;
        const std::set<ParsedValue> distinct(column.cbegin(), column.cend());
        if (distinct.size() < 2)
        {
            continue;
        }

        const bool categorical = std::any_of(distinct.cbegin(), distinct.cend(), [](const ParsedValue& v)
        {
            return v.kind != ParsedValue::Kind::Number;
        });

        std::map<ParsedValue, float> rankMap;
        for (const ParsedValue& value : distinct)
        {
            const float encoded = categorical
                ? static_cast<float>(rankMap.size())
                : static_cast<float>(rankMap.size()) / static_cast<float>(distinct.size() - 1);
            rankMap.emplace(value, encoded);
        }

        ParameterColumn out;
        out.categorical = categorical;
        out.ranks.reserve(column.size());
        for (const ParsedValue& value : column)
        {
            out.ranks.push_back(rankMap.at(value));
        }
        encoding.columns.push_back(std::move(out));
    }

    return encoding;
}

class ConfigurationModel
{
public:
    static constexpr double Noise = 1e-4;
    static constexpr double MinSpread = 0.02;
    static constexpr size_t MaxObservations = 1000;

    ConfigurationModel(ParameterEncoding encoding, const double length,
        const double cap = std::numeric_limits<double>::infinity()) :
        m_Columns(std::move(encoding.columns)),
        m_Length(std::max(length, 1e-6)),
        m_LogCap(std::log(cap))
    {
        m_Observed.assign(encoding.candidateCount, 0);
        m_Variance.assign(encoding.candidateCount, 1.0);
    }

    size_t Candidates() const { return m_Observed.size(); }
    size_t Observations() const { return m_Logs.size(); }
    bool IsObserved(const size_t candidate) const { return candidate < m_Observed.size() && m_Observed[candidate] != 0; }

    void Skip(const size_t candidate)
    {
        if (candidate < m_Observed.size())
        {
            m_Observed[candidate] = 1;
        }
    }

    void Add(const size_t candidate, const double value)
    {
        const size_t candidates = Candidates();
        if (candidate >= candidates)
        {
            return;
        }

        std::vector<float> row(candidates, 0.0f);
        for (const auto& col : m_Columns)
        {
            const float own = col.ranks[candidate];
            if (col.categorical)
            {
                for (size_t c = 0; c < candidates; ++c)
                {
                    row[c] += col.ranks[c] != own ? 1.0f : 0.0f;
                }
            }
            else
            {
                for (size_t c = 0; c < candidates; ++c)
                {
                    row[c] += col.ranks[c] != own ? 0.5f + 0.5f * std::abs(col.ranks[c] - own) : 0.0f;
                }
            }
        }
        for (float& r : row)
        {
            r = std::exp(-r / static_cast<float>(m_Length));
        }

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

    const std::vector<std::pair<double, double>>& Predict() const
    {
        if (!m_Predictions.empty())
        {
            return m_Predictions;
        }

        double lowest = std::numeric_limits<double>::infinity();
        double highest = -std::numeric_limits<double>::infinity();
        for (const double value : m_Logs)
        {
            lowest = std::fmin(lowest, value);
            highest = std::fmax(highest, value);
        }
        highest = std::isfinite(lowest) ? std::min(highest, lowest + m_LogCap) : 0.0;
        std::vector<double> values;
        values.reserve(m_Logs.size());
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
        solved.reserve(values.size());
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

        m_Predictions.reserve(mean.size());
        for (size_t c = 0; c < mean.size(); ++c)
        {
            m_Predictions.emplace_back(centre + spread * mean[c], spread * std::sqrt(m_Variance[c]));
        }
        return m_Predictions;
    }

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
            if (!(sd > 0.0))
            {
                continue;
            }
            const double z = gain / sd;
            const double expected = gain * 0.5 * std::erfc(-z / std::sqrt(2.0))
                + sd * std::exp(-0.5 * z * z) / std::sqrt(2.0 * Pi);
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

    std::vector<ParameterColumn> m_Columns;
    double m_Length;
    double m_LogCap;
    std::vector<uint8_t> m_Observed;
    std::vector<double> m_Logs;
    std::vector<size_t> m_Order;
    std::vector<std::vector<float>> m_Rows;
    std::vector<double> m_Roots;
    std::vector<double> m_Variance;
    mutable std::vector<std::pair<double, double>> m_Predictions;
};

} // namespace ktt
