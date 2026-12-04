#include <cmath>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>

#include "CounterTable.h"
#include "Rows.h"

namespace
{

struct Column
{
    std::string name;
    std::function<std::string(const Row&)> write;
    std::function<void(Row&, const std::string&)> read;
};

Column Number(const std::string& name, double Row::* member, const double scale = 1.0, const bool measured = true)
{
    return {name, [=](const Row& row) { return CsvValue(row.*member * scale); },
        measured ? [=](Row& row, const std::string& cell) { row.*member = cell.empty() ? NaN : std::stod(cell) / scale; }
        : std::function<void(Row&, const std::string&)>()};
}

Column Count(const std::string& name, uint64_t Row::* member, const bool emptyIfZero = false)
{
    return {name, [=](const Row& row) { return emptyIfZero && row.*member == 0 ? "" : std::to_string(row.*member); },
        [=](Row& row, const std::string& cell) { row.*member = cell.empty() ? 0 : static_cast<uint64_t>(std::stod(cell)); }};
}

Column Text(const std::string& name, std::string Row::* member)
{
    return {name, [=](const Row& row) { return CsvText(row.*member); },
        [=](Row& row, const std::string& cell) { row.*member = cell; }};
}

const std::vector<Column>& Columns()
{
    static const std::vector<Column> columns = {
        Text("probe", &Row::probe), Text("operation", &Row::operation), Text("level", &Row::level),
        Count("footprint_bytes", &Row::footprint), Count("width_bytes", &Row::width),
        {"payload", [](const Row& row) { return IsProbeRow(row) ? "random" : ""; }, {}},
        {"active_sms", [](const Row&) { return "all"; }, {}},
        {"duty_pct", [](const Row& row) { return IsProbeRow(row) ? std::to_string(row.duty) : "-"; },
            [](Row& row, const std::string& cell) { row.duty = cell == "-" || cell.empty() ? 100 : std::stoull(cell); }},
        {"valid", [](const Row& row) { return row.valid ? "1" : "0"; },
            [](Row& row, const std::string& cell) { row.valid = cell == "1"; }},
        Number("power_w", &Row::powerW), Number("baseline_w", &Row::baselineW, 1.0, false),
        Number("duration_s", &Row::durationS), Number("energy_j", &Row::energyJ), Number("sm_clock_mhz", &Row::smClockMHz),
        Number("clock_difference_pct", &Row::clockDifference, 100.0, false),
        Number("memory_clock_mhz", &Row::memoryClockMHz), Number("temperature_c", &Row::temperatureC),
        Number("fan_pct", &Row::fanPct), Count("accesses_per_launch", &Row::accesses), Count("launches", &Row::launches),
        Number("active_s", &Row::activeS), Number("bandwidth_gbs", &Row::bandwidthGBs),
        Number("counter_power_w", &Row::counterPowerW), Number("trace_power_w", &Row::tracePowerW),
        Number("instant_power_w", &Row::instantPowerW), Number("average_power_w", &Row::averagePowerW),
        Number("trace_sm_clock_min_mhz", &Row::minClockMHz), Number("trace_sm_clock_max_mhz", &Row::maxClockMHz),
        Text("clock_limiters", &Row::limiters), Number("dynamic_energy_j", &Row::dynamicJ, 1.0, false),
        Number("pj_per_access", &Row::pJPerAccess, 1.0, false),
        Count("registers", &Row::registers, true), Count("blocks_per_sm_fit", &Row::blocksPerSmFit, true),
        Number("measure_s", &Row::measureS),
        {"power_settled", [](const Row& row) { return row.powerSettled >= 0 ? std::to_string(row.powerSettled) : ""; },
            [](Row& row, const std::string& cell) { row.powerSettled = cell.empty() ? -1 : std::stoi(cell); }},
        Number("power_spread_pct", &Row::powerSpreadPct),
        {"note", [](const Row& row) { return CsvText(row.note); }, [](Row& row, const std::string& cell)
        {
            std::stringstream notes(cell);
            std::string note;
            while (std::getline(notes, note, ';'))
            {
                note.erase(0, note.find_first_not_of(' '));
                const bool clock = note.rfind("NVML clock policy ", 0) == 0
                    || (note.rfind("clock limited ", 0) == 0 && note.rfind("clock limited by", 0) != 0);
                if (note.rfind("placement: ", 0) == 0 || note == "run failed" || note.rfind("registers: ", 0) == 0 || clock)
                {
                    AppendNote(row.note, note);
                }
            }
        }},
    };
    return columns;
}

} // namespace

bool IsProbeRow(const Row& row)
{
    return row.level != "baseline" && row.level != "reference" && row.level != "idle";
}

void ApplyTraceToRow(Row& row, const TraceSummary& trace, const bool asPrimaryReading)
{
    row.counterPowerW = trace.counterPowerW;
    row.tracePowerW = trace.sampledPowerW;
    row.instantPowerW = trace.instantPowerW;
    row.averagePowerW = trace.averagePowerW;
    row.minClockMHz = trace.minClockMHz;
    row.maxClockMHz = trace.maxClockMHz;
    row.fanPct = trace.meanFanPct;

    if (asPrimaryReading)
    {
        row.hasPower = !std::isnan(trace.sampledPowerW);
        row.powerW = trace.sampledPowerW;
        row.energyJ = row.powerW * row.durationS;
        row.smClockMHz = trace.meanClockMHz;
        row.memoryClockMHz = trace.meanMemoryClockMHz;
        row.temperatureC = trace.meanTemperatureC;
    }
}

void WriteCsv(const std::vector<Row>& rows, const std::string& file)
{
    std::set<std::string> counterSet;
    for (const auto& row : rows)
    {
        for (const auto& [name, _] : row.counters)
        {
            counterSet.insert(name);
        }
    }
    const std::vector<std::string> counterNames(counterSet.cbegin(), counterSet.cend());

    std::ofstream output(file);
    std::string separator;
    for (const Column& column : Columns())
    {
        output << separator << column.name;
        separator = ",";
    }
    WriteCounterHeader(output, counterNames);
    output << "\n";

    for (const auto& row : rows)
    {
        separator.clear();
        for (const Column& column : Columns())
        {
            output << separator << column.write(row);
            separator = ",";
        }
        WriteCounterCells(output, counterNames, row.counters);
        output << "\n";
    }
}

std::vector<Row> ReadCsv(const std::string& file)
{
    const CsvTable table = ReadCsvTable(file, true);
    const size_t note = table.ColumnIndex("note");
    std::vector<Row> rows;

    for (auto cells : table.rows)
    {
        cells.resize(table.header.size());
        const std::string payload = table.Cell(cells, "payload");
        const std::string sms = table.Cell(cells, "active_sms");
        if ((!payload.empty() && payload != "random") || (!sms.empty() && sms != "all"))
        {
            continue;
        }

        Row row;
        for (const Column& column : Columns())
        {
            if (column.read)
            {
                column.read(row, table.Cell(cells, column.name));
            }
        }
        row.hasPower = !std::isnan(row.powerW);

        for (size_t i = note + 1; i < table.header.size(); ++i)
        {
            if (!cells[i].empty())
            {
                row.counters[table.header[i]] = std::stod(cells[i]);
            }
        }
        rows.push_back(std::move(row));
    }

    return rows;
}
