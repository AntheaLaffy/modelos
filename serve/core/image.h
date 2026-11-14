/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_ACTIVATION_ABI_H
#define MODELOS_IMAGE_ACTIVATION_ABI_H
#include "core.h"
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
#endif
