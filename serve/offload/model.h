/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_MODEL_H
#define MODELOS_STRATA_MODEL_H
#include "data-image.h"
#include "../core/core.h"
struct mos_text_model;
/* Image activation is an owner-driven sequence of disk/CPU/MMU Ops.
 * Create Programs first, then post this activation; bind the provider after
 * poll reaches READY. Retire the provider before retiring this activation. */
int mos_strata_image_post(void **activation);
int mos_strata_image_poll(void *activation);
int mos_strata_image_view(void *activation,struct mos_data_image **data,
                          const void **raw,mos_u64 *raw_bytes);
int mos_strata_image_retire(void *activation);
int mos_strata_image_memory(void *activation,mos_u64 output[2]);
/* Create/prepare_poll load Programs before binding the expert source disk.
 * Bind then borrows a READY data activation and its raw source through close. The returned owner retains its own programs,
 * controls, CPU state, text and frame, including a failed/uncertain open.
 * Every successful poll joins MODEL/native/CPU fences and returns the exclusive
 * device channel. Owner serializes all calls; there is no model singleton. */
int mos_strata_model_create(void **model);
int mos_offload_image_describe(struct mos_model_description *description);
int mos_strata_model_prepare_poll(void *model);
int mos_strata_model_bind(void *model,struct mos_data_image *,const void *,mos_u64);
int mos_strata_model_bind_poll(void *model);
int mos_strata_model_reset_post(void *model);
int mos_strata_model_reset_poll(void *model);
struct mos_speculation;
mos_u32 mos_strata_model_capacity(void *model);
/* Request pins the immutable input span and optional verification descriptor
 * through poll. Multi-row work uses the prefill/verification graph. Returned
 * output is a model-owned view, valid until its next post/reset/retirement. */
int mos_strata_model_post(void *model,mos_u32 phase,const int *tokens,mos_u32 rows,mos_u32 position,
 struct mos_speculation *verify);
int mos_strata_model_poll(void *model,const int **output,mos_u32 *rows);
/* Poll starts retirement at READY with no live Requests/Steps. Caller keeps
 * the handle through0/error;1 frees it. The compatibility close waits here. */
int mos_strata_model_close_poll(void *model);
int mos_strata_model_close(void *model);
/* output has MOS_PROFILE_WORDS entries, using platform/profile.h. */
int mos_strata_model_profile(void *model,mos_u32 op,mos_u64 *output);
int mos_strata_model_memory(void *model,mos_u64 output[3]);
struct mos_text_model *mos_strata_model_text(void *model);
#endif
