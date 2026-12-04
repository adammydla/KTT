// CUPTI counter names, architecture filters (min_cc), and chip alias resolution from tools/counters.json.
#pragma once

#include <map>
#include <ostream>
#include <string>
#include <vector>

std::vector<std::string> ModelCounters(const std::string& tableFile, double computeCapability = 0.0);

std::string CanonicalCounter(const std::string& name);

// Canonicalizes a map of CUPTI counters and provides sorted CSV header/row helpers shared across probe, validation and recount CSVs.
std::map<std::string, double> CanonicalizeCounters(const std::map<std::string, double>& counters);
void WriteCounterHeader(std::ostream& output, const std::vector<std::string>& counterNames);
void WriteCounterCells(std::ostream& output, const std::vector<std::string>& counterNames,
    const std::map<std::string, double>& canonicalCounters);
