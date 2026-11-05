// SPDX-License-Identifier: MIT
// The existing load generator's exact IDs/final-text predicate, shared with
// the closed HTTP gate. Completion and per-token SSE remain parser checks.
#include "gate.h"
#include <cstring>
extern "C" int modelos_gate_exact(const int32_t *expected,size_t n,
 const char *text,size_t bytes,const int32_t *actual,size_t m,
 const char *actual_text,size_t actual_bytes,int ids_required) {
 return bytes==actual_bytes&&(!bytes||!std::memcmp(text,actual_text,bytes))&&
  (!ids_required||(n==m&&(!n||!std::memcmp(expected,actual,n*sizeof(*expected)))));
}
