/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_IMAGE_READ_H
#define MODELOS_NATIVE_IMAGE_READ_H
#include "native-image.h"
/* Caller owns the selected reader, immutable expected header and RAM Object
 * throughout materialization. One pass does at most one bounded transport
 * call; the transport itself still completes that call synchronously. */
struct mos_native_image_read {u64 cursor;};
static inline int mos_native_image_read_poll(struct mos_native_image_read *read,
    void *reader,const struct mos_native_model_header *expected,u8 *ram,u64 capacity)
{
    if(!read || !reader || !expected || !ram || !expected->programs_bytes ||
       expected->programs_bytes>~0ULL-511 || expected->programs_offset<4096 ||
       expected->programs_offset>expected->bytes)return -22;
    u64 programs=(expected->programs_bytes+511)&~511ULL;
    if(programs>expected->bytes-expected->programs_offset || programs>~0ULL-4096 ||
       capacity<4096+programs || read->cursor>4096+programs)return -22;
    if(!read->cursor) {
        int rc=role_native_image_stream_read(reader,0,ram,4096);
        if(rc)return rc<0?rc:-5;
        if(memcmp(ram,expected,sizeof(*expected)))return -22;
        read->cursor=4096;return 0;
    }
    if(read->cursor<4096 || read->cursor&511)return -22;
    u64 at=read->cursor-4096;
    if(at==programs)return 1;
    u32 bytes=programs-at>1U<<20?1U<<20:(u32)(programs-at);
    int rc=role_native_image_stream_read(reader,expected->programs_offset+at,ram+4096+at,bytes);
    if(rc)return rc<0?rc:-5;
    read->cursor+=bytes;
    return read->cursor==4096+programs?1:0;
}
#endif
