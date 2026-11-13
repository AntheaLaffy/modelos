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
static inline int mos_native_descriptor_read_poll(struct mos_native_descriptor_read *read,
    void *reader,const void *page,u64 disk_bytes,void *ram,u64 capacity,
    struct mos_native_descriptor *out)
{
    if(!read || !reader || !page || !ram || !out)return -22;
    struct mos_native_descriptor_locator loc;
    int rc=mos_native_descriptor_locate(page,disk_bytes,&loc);if(rc)return rc;
    struct mos_native_model_header image;memcpy(&image,page,sizeof(image));
    u64 bytes=(loc.bytes+511)&~511ULL;
    if(capacity<bytes || read->cursor>bytes || read->cursor&511)return -22;
    if(!read->bound) {
        if(read->cursor || read->done)return -22;
        read->reader=reader;read->ram=ram;read->image=image;read->locator=loc;read->bound=true;
    } else if(read->reader!=reader || read->ram!=ram ||
              memcmp(&read->image,&image,sizeof(image)) ||
              memcmp(&read->locator,&loc,sizeof(loc)))return -22;
    if(read->done) {
        if(read->view.data!=ram || read->view.header.bytes!=loc.bytes || read->cursor!=bytes)return -22;
        *out=read->view;return 1;
    }
    if(read->cursor<bytes) {
        u32 count=bytes-read->cursor>1U<<20?1U<<20:(u32)(bytes-read->cursor);
        rc=role_native_image_stream_read(reader,loc.offset+read->cursor,(u8 *)ram+read->cursor,count);
        if(rc)return rc<0?rc:-5;
        read->cursor+=count;
        if(read->cursor<bytes)return 0;
    }
    rc=mos_native_descriptor_parse(ram,loc.bytes,&image,&read->view);if(rc)return rc;
    read->done=true;*out=read->view;return 1;
}
#endif
