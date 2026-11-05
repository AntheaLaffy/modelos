/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_EXACT_GATE_H
#define MODELOS_EXACT_GATE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int modelos_gate_exact(const int32_t *expected,size_t expected_count,
 const char *expected_text,size_t expected_bytes,const int32_t *actual,
 size_t actual_count,const char *actual_text,size_t actual_bytes,int ids_required);
#ifdef __cplusplus
}
#endif
#endif
