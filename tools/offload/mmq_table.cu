// SPDX-License-Identifier: MIT
// Print the MMQ launch table Strata's prompt path takes from ggml (its vendored
// mmq.cuh): for each weight type, row fallback and column tile J, the config
// ggml_cuda_mmq_get_config returns for this device, its shared memory size,
// stream-k use and activation layout. Compiled against the same headers and
// for the same device as Strata's MMQ modules; serve/image/prefill_modules.py
// runs it at Image build and turns the rows into the runtime's table.
// Usage: mmq_table <compute capability as ggml writes it> <ggml type>...
#include "common.cuh"
#include "mmq.cuh"
#include <cstdio>
#include <cstdarg>
#include <cstdlib>

// The headers' GGML_ASSERT reports through ggml's abort hook.
extern "C" void ggml_abort(const char *file, int line, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "%s:%d: ", file, line);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::abort();
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s cc type...\n", argv[0]);
        return 2;
    }
    const int cc = std::atoi(argv[1]);
    for (int a = 2; a < argc; ++a) {
        const ggml_type type = (ggml_type) std::atoi(argv[a]);
        for (int fallback = 0; fallback < 2; ++fallback) {
            for (int J = 8; J <= 128; J += 8) {
                const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(type, J, fallback != 0, cc);
                if (c.type == GGML_TYPE_COUNT) continue;
                std::printf("%d %d %d %d %d %d %d %zu %d\n", (int) type, fallback, J, c.I, c.nthreads, c.occupancy,
                            (int) ggml_cuda_mmq_get_stream_k(type, J, fallback != 0, cc), mmq_get_nbytes_shared(c, cc),
                            (int) mmq_get_q8_1_ds_layout(type));
            }
        }
    }
    return 0;
}
