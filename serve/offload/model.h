/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_STRATA_MODEL_H
#define MODELOS_STRATA_MODEL_H
#include "data-image.h"
struct mos_text_model;
/* Caller owns a READY Image data activation and its raw source borrow.
 * Keep both alive through close. The returned owner retains its own programs,
 * controls, CPU state, text and frame, including a failed/uncertain open.
 * Every successful poll joins MODEL/native/CPU fences and returns the exclusive
 * device channel. Owner serializes all calls; there is no model singleton. */
int mos_strata_model_open(void **model,struct mos_data_image *,const void *,mos_u64);
int mos_strata_model_post(void *model,mos_u32 token,mos_u32 position);
int mos_strata_model_poll(void *model,mos_u32 *output);
int mos_strata_model_close(void *model);
struct mos_text_model *mos_strata_model_text(void *model);
#endif
