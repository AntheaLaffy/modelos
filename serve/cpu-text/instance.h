/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_TEXT_INSTANCE_H
#define MODELOS_TEXT_INSTANCE_H
#include "tokenizer.h"

/* The generated module is the prefix passed to every Wasm function. Its
 * call-depth guard belongs to the same instance, just like memory and tables.
 */
struct mos_text_instance {
    w2c_mos__text module;
    uint32_t call_depth;
};
#endif
