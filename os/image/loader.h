/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_LOADER_ABI_H
#define MODELOS_IMAGE_LOADER_ABI_H
#include "../../serve/offload/data-image.h"
#include "../../serve/offload/moves.h"
/* Current Linux/provider boundary; Rust owns the complete activation state.
 * Ports are copied at post. No model geometry or object count belongs here. */
struct mos_image_activation_ports {
 int (*source_find)(u32 *);
 int (*source_location)(u32,u64 *,u64 *);
 int (*restore_post)(u32),(*restore_poll)(u32);
 int (*acquire)(u32,struct mos_object_id *,u64 *);
 int (*put)(u32),(*release)(u32);
 int (*allocate)(u32,u64,u64,struct mos_object_id *);
 void *(*address)(struct mos_object_id,u64);
 int (*free)(struct mos_object_id);
 int (*object_location)(struct mos_object_id,u64 *,u64 *,u32 *);
 const char *(*source_name)(void);
 int (*source_view)(const void *,u64,u64 *,u64 *,const struct mos_disk_extent **,u32 *);
 int (*disk_open)(const char *,struct mos_strata_disk **);
 u64 (*disk_bytes)(struct mos_strata_disk *);
 void (*disk_close)(struct mos_strata_disk *);
 int (*bind_view)(struct mos_strata_disk *,u32,const struct mos_disk_extent *,u32);
 int (*unbind_view)(u32);
 int (*data_start)(struct mos_data_image *,const struct mos_data_source *,const void *,
     mos_u64,mos_u32,struct mos_program_resident *,mos_u32,struct mos_program_mapping *,mos_u32);
 int (*data_poll)(struct mos_data_image *),(*data_retire)(struct mos_data_image *);
 u64 data_bytes;u32 bank_stride,map_stride,source_index,scratch_slot;
};
int mos_image_activation_post(const struct mos_image_activation_ports *,void **);
int mos_image_activation_poll(void *);
int mos_image_activation_view(void *,struct mos_data_image **,const void **,u64 *);
int mos_image_activation_memory(void *,u64 *);
int mos_image_activation_retire(void *);
#endif
