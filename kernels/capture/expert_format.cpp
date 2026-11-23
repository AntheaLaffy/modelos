// SPDX-License-Identifier: MIT
// SPDX-License-Identifier: MIT
// Query the existing Strata CPU format library; no Expert arithmetic runs.
#include "strata/kernels/cpu/native_expert.hpp"
#include <iostream>
#include <string>

int main() {
    int gate, down;
    int64_t embedding, hidden;
    while (std::cin >> gate >> down >> embedding >> hidden) {
        strata::kernels::cpu::NativeFmt format;
        std::string error;
        if (!strata::kernels::cpu::native_fmt(gate, down, embedding, hidden, format, error)) {
            std::cerr << error << '\n';
            return 2;
        }
        std::cout << format.n_embd << ' ' << format.n_ff << ' '
                  << format.gu_type << ' ' << format.d_type << ' '
                  << format.gu_row << ' ' << format.d_row << ' '
                  << format.up_off << ' ' << format.down_off << ' '
                  << format.tail_off << ' ' << format.bytes << ' '
                  << format.act_bytes << ' ' << format.h_bytes << ' '
                  << format.had_block << " 0\n";
    }
    return std::cin.eof() ? 0 : 2;
}
