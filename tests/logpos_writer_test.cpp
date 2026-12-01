#include "strata/program/logpos.hpp"
#include <cassert>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <deque>
#include <sstream>
#include <limits>
#include <string>
#include <vector>

int main() {
    struct Model {
        bool enabled = true;
        int resets = 0, enables = 0;
        void reset() { ++resets; }
        void abl_enable(bool value) { ++enables; enabled = value; }
    } model;
    model.abl_enable(false); // A preceding generation requested abl=0.
    strata::program::prepare_logpos_model(model, true);
    assert(model.enabled && model.resets == 1 && model.enables == 2);
    Model unloaded;
    strata::program::prepare_logpos_model(unloaded, false);
    assert(unloaded.resets == 1 && unloaded.enables == 0);
    std::atomic<bool> stop{false}, quit{false};
    std::deque<std::string> lines;
    auto receive = [&](const std::string& line) {
        if (strata::program::queue_input(line, stop, quit)) lines.push_back(line);
    };
    receive("STOP"); receive("LOGPOS 1,2");
    assert(lines.front() == "LOGPOS 1,2"); lines.pop_front();
    strata::program::begin_logpos(stop);
    assert(!strata::program::logpos_cancelled(stop, quit));
    receive("STOP");
    assert(strata::program::logpos_cancelled(stop, quit));
    strata::program::begin_logpos(stop);
    receive("LOGPOS 3,4"); receive("QUIT");
    assert(strata::program::logpos_cancelled(stop, quit));
    assert(lines.front() == "LOGPOS 3,4"); lines.pop_front();
    assert(lines.front() == "QUIT");
    strata::program::begin_logpos(stop);
    assert(strata::program::logpos_cancelled(stop, quit));
    const char* tmp = std::getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = ".";
    const std::string path = std::string(tmp) + "/logpos-writer-test-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tsv";
    std::string err;
    strata::program::LogposWriter writer;
    assert(writer.open(path.c_str(), "2", 3, err));
    assert(writer.write(0, 2, {0.f, 1.f, 1.f}, err));
    assert(writer.flush(err));
    std::ifstream input(path);
    size_t pos; int target, top, hit; double lp, top_lp;
    input >> pos >> target >> lp >> top >> top_lp >> hit;
    std::string first, second, extra;
    input >> first >> second;
    assert(first.find(':') != std::string::npos && second.find(':') != std::string::npos);
    assert(!(input >> extra));
    assert(pos == 0 && target == 2 && top == 1 && hit == 0);
    assert(std::abs(lp + std::log(2.0 + std::exp(-1.0))) < 1e-9);
    strata::program::LogposWriter duplicate;
    assert(!duplicate.open(path.c_str(), "2", 3, err));
    assert(!writer.write(1, 0, {std::numeric_limits<float>::infinity(), 0.f, 0.f}, err));
    const std::string raw_path = path + ".f32";
    const std::vector<float> raw_row{0.f, -0.f, 1.25f};
    {
        strata::program::LogposWriter raw;
        assert(!raw.open(raw_path.c_str(), "2", 3, err, true));
        assert(raw.open(raw_path.c_str(), nullptr, 3, err, true));
        assert(!raw.write(0, 0, {1, 2, 3, 4}, err));
        assert(raw.write(0, 1, raw_row, err));
        assert(raw.flush(err));
    }
    std::ifstream binary(raw_path, std::ios::binary);
    std::vector<float> back(raw_row.size());
    assert(binary.read(reinterpret_cast<char*>(back.data()), back.size() * sizeof(float)));
    assert(binary.peek() == std::char_traits<char>::eof());
    assert(std::memcmp(raw_row.data(), back.data(), raw_row.size() * sizeof(float)) == 0);
    binary.close();
    std::remove(raw_path.c_str());
    return 0;
}
