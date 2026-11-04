/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PRODUCTION_TEXT_H
#define MODELOS_PRODUCTION_TEXT_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stddef.h>
#endif
void mos_text_set_entropy(int (*fill)(unsigned char *,size_t));
void mos_text_set_clock(unsigned long long (*clock)(void));
int mos_text_init(const void *json,size_t bytes,size_t slots);
int mos_text_encode(const void *text,size_t bytes,unsigned int *output,size_t capacity);
int mos_text_reset(size_t slot);
int mos_text_step(size_t slot,unsigned int token,unsigned int final_token,void *output,size_t capacity);
int mos_text_http_open(const void *body,size_t bytes,void *wire,size_t capacity);
int mos_text_http_event(unsigned int id,unsigned int op,unsigned int value,void *output,size_t capacity);
void mos_text_http_drop(unsigned int id);
void mos_text_profile(unsigned int op,unsigned long long output[4]);
#endif
