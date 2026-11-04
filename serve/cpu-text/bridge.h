/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PRODUCTION_TEXT_H
#define MODELOS_PRODUCTION_TEXT_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stddef.h>
#endif
void mos_text_set_entropy(int (*fill)(unsigned char *,size_t));
int mos_text_init(const void *json,size_t bytes,size_t slots);
int mos_text_encode(const void *text,size_t bytes,unsigned int *output,size_t capacity);
int mos_text_reset(size_t slot);
int mos_text_step(size_t slot,unsigned int token,unsigned int final_token,void *output,size_t capacity);
#endif
