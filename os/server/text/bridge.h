/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PRODUCTION_TEXT_H
#define MODELOS_PRODUCTION_TEXT_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdbool.h>
#include <stddef.h>
#endif
void mos_text_set_entropy(int (*fill)(unsigned char *, size_t));
void mos_text_set_clock(unsigned long long (*clock)(void));
/* One model owns an owner/encoder pair and both Wasm heaps/tables/guards.
 * Caller supplies zeroed64B-aligned metadata of model_bytes(), pins every
 * operand through CPU Ops, and serializes init/close. Kernel models supply
 * disjoint owned linear/table regions (two equal slices); host controls use
 * the WABT allocator with memory=NULL. No fixed model-count table exists.
 * Close rejects live Requests, including terminal-but-not-dropped IDs. */
struct mos_text_model;
struct mos_text_model_memory {void *linear,*table;size_t linear_bytes,table_bytes;};
size_t mos_text_model_bytes(void);
int mos_text_model_close(struct mos_text_model *model);
int mos_text_model_init(struct mos_text_model *model, size_t storage_bytes, const struct mos_text_model_memory *memory, const void *json, size_t bytes, size_t slots);
int mos_text_model_encode(struct mos_text_model *model, const void *text, size_t bytes, unsigned int *output, size_t capacity);
int mos_text_model_http_prepare(struct mos_text_model *model, const void *body, size_t bytes, void *wire, size_t capacity);
size_t mos_text_model_http_available(struct mos_text_model *model);
int mos_text_model_http_adopt(struct mos_text_model *model, void *wire, size_t bytes);
int mos_text_model_http_open(struct mos_text_model *model, const void *body, size_t bytes, void *wire, size_t capacity);
int mos_text_model_http_event(struct mos_text_model *model, unsigned int id, unsigned int op, unsigned int value, void *output, size_t capacity);
void mos_text_model_http_drop(struct mos_text_model *model, unsigned int id);
void mos_text_model_profile(struct mos_text_model *model, unsigned int op, unsigned long long output[4]);
int mos_text_model_reset(struct mos_text_model *model, size_t slot);
int mos_text_model_step(struct mos_text_model *model, size_t slot, unsigned int token, unsigned int final_token, void *output, size_t capacity);
int mos_text_init(const void *json, size_t bytes, size_t slots);
int mos_owner_text_init(void);
int mos_text_http_image(const void *,size_t,const char *,unsigned int);
int mos_owner_text_image(void);
int mos_owner_text_post_open_named(const char *,struct mos_text_model *,const void *,size_t,void *,size_t);
int mos_owner_text_post_open_routed(struct mos_text_model *,const void *,size_t,void *,size_t);
int mos_owner_text_post_open_for(struct mos_text_model *, const void *, size_t, void *, size_t);
int mos_owner_text_event_for(struct mos_text_model *, unsigned int, unsigned int, unsigned int, void *, size_t);
void mos_owner_text_drop_for(struct mos_text_model *, unsigned int);
int mos_owner_text_post_open(const void *, size_t, void *, size_t);
/* Returns the fenced prepared wire; the HTTP owner adopts decoder IDs when
 * this Model has credits, retaining the wire on its connection meanwhile. */
bool mos_owner_text_poll_open(int *);
int mos_owner_text_event(unsigned int, unsigned int, unsigned int, void *, size_t);
void mos_owner_text_drop(unsigned int);
int mos_text_encode(const void *text, size_t bytes, unsigned int *output, size_t capacity);
int mos_text_reset(size_t slot);
int mos_text_step(size_t slot, unsigned int token, unsigned int final_token, void *output,
                  size_t capacity);
int mos_text_http_open(const void *body, size_t bytes, void *wire, size_t capacity);
/* One serialized encoder may run alongside serialized owner adopt/event/drop.
 * Prepared rows have no live IDs until the owner adopts their fenced wire. */
int mos_text_http_prepare(const void *body, size_t bytes, void *wire, size_t capacity);
size_t mos_text_http_available(void);
int mos_text_http_adopt(void *wire, size_t bytes);
int mos_text_http_event(unsigned int id, unsigned int op, unsigned int value, void *output,
                        size_t capacity);
void mos_text_http_drop(unsigned int id);
void mos_text_profile(unsigned int op, unsigned long long output[4]);
#endif
