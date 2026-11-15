/* SPDX-License-Identifier: MIT */
/* Bind WABT's existing guard to instance state, without native TLS or changing
 * generated algorithms. Every generated Wasm function receives `instance`.
 */
#include "instance.h"
#define wasm_rt_call_stack_depth (((struct mos_text_instance *)instance)->call_depth)
#include "tokenizer.c"
