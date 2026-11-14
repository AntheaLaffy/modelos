/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_H
#define MODELOS_IMAGE_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stdbool.h>
#include <stdint.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#endif
#include "native.h"
#include "payload.h"
/* Image owns the model's immutable description. Engine and provider adapters
 * import it here; Image does not import Engine or Request definitions. */
enum mos_image_format {MOS_IMAGE_UNKNOWN=0,MOS_IMAGE_NATIVE=1,MOS_IMAGE_GRAPH=2};
struct mos_model_description {const char *name;u64 context;u32 vocab;u64 key;};
struct mos_image_text_source {u64 offset,bytes;};
int mos_image_directory_text(const void *,u64,struct mos_image_text_source *);
/* Opaque architecture catalogue; Models owns the Program role schema. */
int mos_image_directory_prompt(const void *,u64,struct mos_image_text_source *);
/* Opaque immutable state extent; Memory owns its checkpoint schema. */
int mos_image_directory_state(const void *,u64,struct mos_image_text_source *);
/* Original logical disk extents and object keys belong to this selected Image. */
int mos_image_directory_catalog(const void *,u64,struct mos_image_text_source *);
int mos_image_directory_experts(const void *,u64,struct mos_image_text_source *);
int mos_image_directory_live(const void *,u64,struct mos_image_text_source *);

struct mos_data_image;
/* Linux owner adapter to the Rust Image activation state machine.
 * The Image/model pointers and every pending fence remain owned on failure. */
struct mos_image_activation_step {
 u32 phase;int error;void *model,*image;struct mos_model_description description;
};
struct mos_image_activation_step_ports {
 int (*image_poll)(void *);
 int (*image_view)(void *,struct mos_data_image **,const void **,u64 *);
 int (*model_create)(void **,const void *,u64);
 int (*model_prepare_poll)(void *);
 int (*model_bind)(void *,struct mos_data_image *,const void *,u64);
 int (*model_bind_poll)(void *);
 int (*model_describe)(void *,struct mos_model_description *);
 int (*state_post)(void *);
 int (*state_poll)(void *);
};
int mos_image_activate_poll(struct mos_image_activation_step *,const struct mos_image_activation_step_ports *);
struct mos_image_weight_plan {
 u64 bytes,granule,span;u32 parts,reserved;u64 metadata_bytes;
};
int mos_image_weight_plan(u64,u64,u64,u32,struct mos_image_weight_plan *);
#endif
