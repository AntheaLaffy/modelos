// SPDX-License-Identifier: MIT
// /proc/PID/stat reports a thread group's CPU. Count each Tgid exactly once.
#pragma once
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>
#include <unistd.h>
inline double modelos_process_cpu(const std::vector<int>& pids,
                                  const std::string& proc = "/proc") {
    std::set<int> groups;
    for (int pid : pids) {
        std::ifstream status(proc + "/" + std::to_string(pid) + "/status");
        std::string line; int group = 0;
        while (std::getline(status, line)) {
            if (line.rfind("Tgid:", 0) == 0) {
                std::istringstream(line.substr(5)) >> group;
                break;
            }
        }
        if (group <= 0) throw std::runtime_error("Missing guest Tgid");
        groups.insert(group);
    }
    double ticks = 0;
    for (int group : groups) {
        std::ifstream stat(proc + "/" + std::to_string(group) + "/stat");
        std::string line;
        if (!std::getline(stat, line)) throw std::runtime_error("Guest CPU counter vanished");
        auto end = line.rfind(')');
        if (end == std::string::npos) throw std::runtime_error("Malformed proc stat");
        std::istringstream fields(line.substr(end + 2)); std::string field;
        for (int i = 0; i <= 12; i++) {
            if (!(fields >> field)) throw std::runtime_error("Short proc stat");
            if (i == 11 || i == 12) ticks += std::stoull(field);
        }
    }
    return ticks / sysconf(_SC_CLK_TCK);
}
