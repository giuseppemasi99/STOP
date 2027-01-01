#pragma once
#include "demands.h"
#include <filesystem>
#include <map>
#include <unordered_map>

// One shared demand stream. Each machine has a lookup from reference row to local row.
class HardwareProfiles {
    struct Profile {
        DemandDataset data;
        std::vector<std::size_t> rows;
        double gflops_per_second = 0;
        double wh_per_gflop = 0;
        Profile(const std::string& path, const std::string& model, const std::string& mode)
            : data(path, model, mode, true) {}
    };
    std::map<std::string, Profile> profiles_;
    std::vector<std::string> machines_;
    std::string reference_;

public:
    HardwareProfiles(const std::filesystem::path& file, const std::string& model,
                     const std::string& mode, int count) {
        if (mode != "gross" && mode != "incremental")
            throw std::invalid_argument("Hardware profiles require gross or incremental execution");
        std::ifstream in(file);
        if (!in) throw std::runtime_error("Cannot open hardware configuration: " + file.string());
        const auto config = nlohmann::json::parse(in);
        reference_ = config.at("reference").get<std::string>();
        const auto order = config.at("machines").get<std::vector<std::string>>();
        if (order.empty() || count <= 0) throw std::invalid_argument("Empty hardware assignment");
        const auto load = [&](const std::string& id) {
            if (id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
                throw std::invalid_argument("Invalid hardware profile name: " + id);
            auto root = file.parent_path() / config.at("profiles").at(id).get<std::string>();
            auto path = root / (model == "Yolo" ? "yolo" : "whisper") / "demands.json";
            profiles_.try_emplace(id, path.string(), model, mode);
        };
        load(reference_);
        for (int k = 0; k < count; ++k) {
            machines_.push_back(order[k % order.size()]);
            load(machines_.back());
        }
        const auto& ref = reference();
        for (auto& [id, profile] : profiles_) {
            const auto& data = profile.data;
            if (data.size() != ref.size()) throw std::runtime_error("Demand count mismatch in " + id);
            std::unordered_map<std::string, std::size_t> index;
            for (std::size_t i = 0; i < data.size(); ++i)
                if (!index.emplace(data.key(i), i).second)
                    throw std::runtime_error("Duplicate demand in " + id + ": " + data.key(i));
            // Fixed hardware assumptions are independent of all replay outcomes.
            const auto& spec = config.at("dispatcher").at(id);
            profile.gflops_per_second = spec.at("gflops_per_second").get<double>();
            const double watts = spec.at("power_w").get<double>();
            if (!std::isfinite(profile.gflops_per_second) || profile.gflops_per_second <= 0 ||
                !std::isfinite(watts) || watts <= 0)
                throw std::invalid_argument("Invalid dispatcher hardware estimates for " + id);
            profile.wh_per_gflop = watts / (3600.0 * profile.gflops_per_second);
            for (std::size_t i = 0; i < ref.size(); ++i) {
                const auto it = index.find(ref.key(i));
                if (it == index.end() || data.input(it->second) != ref.input(i))
                    throw std::runtime_error("Mismatched input in " + id + ": " + ref.key(i));
                profile.rows.push_back(it->second);
            }
        }
    }

    const DemandDataset& reference() const { return profiles_.at(reference_).data; }
    const std::vector<std::string>& machines() const { return machines_; }
    double capacity(int k) const { return profiles_.at(machines_.at(k)).gflops_per_second; }
    double energy_rate(int k) const { return profiles_.at(machines_.at(k)).wh_per_gflop; }
    const Demand& outcome(int k, std::size_t reference_row) const {
        const auto& profile = profiles_.at(machines_.at(k));
        return profile.data.at(profile.rows.at(reference_row));
    }
};
