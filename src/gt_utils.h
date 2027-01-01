#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

struct GeantTrace {
    nlohmann::json sites;
    std::vector<std::string> countries;
    std::vector<std::vector<double>> bytes_per_second;

    static nlohmann::json read(const std::string& path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("Cannot open network data: " + path);
        return nlohmann::json::parse(input);
    }

    GeantTrace(const std::string& trace_file, const std::string& sites_file,
               int machines, int steps, std::vector<std::string> order = {}) : sites(read(sites_file)) {
        const auto trace = read(trace_file);
        const auto& first = trace.at("0");
        if (!first.is_object() || first.empty()) throw std::runtime_error("Empty network trace");
        if (order.empty()) {
            for (auto it = first.begin(); it != first.end(); ++it) order.push_back(it.key());
        }
        if (order.size() != first.size()) throw std::invalid_argument("Expected all trace countries");
        for (const auto& country : order) {
            if (!first.contains(country) || std::find(countries.begin(), countries.end(), country) != countries.end())
                throw std::invalid_argument("Unknown or duplicate country: " + country);
            const auto& site = sites.at(country);
            if (site.at("distance_km").get<double>() <= 0 ||
                site.at("ci_g_per_kwh").get<double>() < 0 ||
                site.at("path").back() != country)
                throw std::runtime_error("Invalid network site: " + country);
            countries.push_back(country);
        }
        // Additional machines are replicas at the same sites with independent links.
        if (countries.size() > size_t(machines)) countries.resize(machines);
        const auto count = countries.size();
        for (size_t i = count; i < size_t(machines); ++i) countries.push_back(countries.at(i % count));
        for (int t = 0; t < steps; ++t) {
            const auto& row = trace.at(std::to_string(t));
            auto& rates = bytes_per_second.emplace_back();
            for (const auto& country : countries) {
                double rate = row.at(country).get<double>() * 1e9 / 8.0;
                if (!std::isfinite(rate) || rate <= 0)
                    throw std::runtime_error("Invalid residual bandwidth for " + country);
                rates.push_back(rate);
            }
        }
    }
};
