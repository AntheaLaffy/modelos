/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_DESCRIPTOR_READ_H
#define MODELOS_NATIVE_DESCRIPTOR_READ_H
#include "native-descriptor.h"
/* Header page, selected reader and directory RAM are caller-owned. This
 * cursor owns no hardware/mapping and never changes the selected disk. One
 * call performs at most one synchronous <=1MiB transport operation. The
 * descriptor view is published only after the entire directory is checked. */
struct mos_native_descriptor_read {
    u64 cursor;
    void *reader,*ram;
    struct mos_native_model_header image;
    struct mos_native_descriptor_locator locator;
    struct mos_native_descriptor view;
    bool bound,done;
};
typedef int (*mos_native_descriptor_read_fn)(void *,u64,void *,u32);
int mos_native_descriptor_read_poll(struct mos_native_descriptor_read *,
    void *,const void *,u64,void *,u64,struct mos_native_descriptor *,
    mos_native_descriptor_read_fn);
#endif
