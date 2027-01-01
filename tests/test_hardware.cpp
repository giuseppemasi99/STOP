#include "model/hardware.h"
#include <chrono>
#include <iostream>

using nlohmann::json;
namespace fs = std::filesystem;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Fixture {
    fs::path root = fs::temp_directory_path() /
        ("stop-hardware-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    void save(const fs::path& path, const json& value) {
        fs::create_directories((root / path).parent_path());
        std::ofstream(root / path) << value;
    }
    ~Fixture() { std::error_code ec; fs::remove_all(root, ec); }
};

static json image(const char* key, bool correct, double joules, int repetitions) {
    json row = {{"image", key}, {"ground_truth_label", "cat"}, {"width", 10},
                {"height", 20}, {"input_bytes", 100}};
    for (auto model : {"nano", "medium", "large"}) {
        row["models"][model] = {
            {"gflops", 2}, {"correct", correct}, {"inference_time_ms", 999},
            {"energy", {{"window_s", 1.0}, {"repetitions", repetitions},
                        {"measured_components_sum_j", joules},
                        {"incremental", {{"measured_components_sum_j", joules / 2}}}}}};
    }
    return row;
}

int main() {
    try {
        Fixture f;
        f.save("profiles.json", {{"reference", "a"}, {"machines", {"b", "a"}},
                                 {"profiles", {{"a", "first"}, {"b", "second"}}}});
        auto config = f.root / "profiles.json";
        auto spec = json::parse(std::ifstream(config));
        spec["dispatcher"]["a"] = {{"gflops_per_second", 111}, {"power_w", 100}};
        spec["dispatcher"]["b"] = {{"gflops_per_second", 222}, {"power_w", 150}};
        f.save("profiles.json", spec);
        f.save("first/yolo/demands.json", json::array({image("cat", true, 3, 5), image("dog", false, 3, 5)}));
        auto other = json::array({image("dog", true, 4, 10), image("cat", false, 6, 10)});
        f.save("second/yolo/demands.json", other);
        HardwareProfiles gross(config, "Yolo", "gross", 3);
        HardwareProfiles net(config, "Yolo", "incremental", 2);
        require(gross.capacity(0) == 222 && gross.capacity(1) == 111, "fixed service rate");
        require(gross.energy_rate(0) == net.energy_rate(0) &&
                gross.energy_rate(0) == 150.0 / (3600*222), "fixed energy rate");
        require(gross.outcome(0, 0).execution[0].joules == 6, "match reordered IDs");
        require(gross.outcome(0, 0).execution[0].seconds == .1, "burst duration");
        require(net.outcome(0, 0).execution[0].joules == 3, "incremental energy");
        require(gross.outcome(0, 0).performance[0] == 0 && gross.outcome(1, 0).performance[0] == 100,
                "machine-specific score");
        require(gross.outcome(2, 0).execution[0].joules == 6, "profile cycle");
        auto rejects = [&](const json& rows) {
            f.save("second/yolo/demands.json", rows);
            try { HardwareProfiles bad(config, "Yolo", "gross", 2); }
            catch (const std::exception&) { return; }
            throw std::runtime_error("invalid profile accepted");
        };
        rejects(json::array({other[0], other[0]}));
        rejects(json::array({other[0]}));
        auto invalid = other;
        invalid[0]["input_bytes"] = 101;
        rejects(invalid);
        other[0]["models"]["nano"]["energy"]["repetitions"] = 0;
        rejects(other);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
