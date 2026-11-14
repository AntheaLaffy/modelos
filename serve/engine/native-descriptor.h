/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_NATIVE_DESCRIPTOR_H
#define MODELOS_NATIVE_DESCRIPTOR_H
#include "native-image.h"
/* Little-endian disk records. SM120's owner is little-endian; all packed
 * records are copied before use. Strings/tables borrow immutable input RAM
 * until the last Instance/Program using the descriptor has retired. */
struct mos_native_descriptor_locator {
    u8 magic[8];u64 offset,bytes;u32 version,reserved;
} __attribute__((packed));
struct mos_native_descriptor_header {
    u8 magic[8];u32 version,header_bytes;u64 bytes,key;
    u32 family,layers,hidden,intermediate,query_heads,kv_heads,head_dim,vocab;
    u32 epsilon_bits,sequence,output,batch,rows,kv_slots;
    u32 attention_backend,attention_maximum,name,tensor_count,program_count;
    u32 tensors,programs,strings;
} __attribute__((packed));
struct mos_native_descriptor_tensor {
    u32 name,flags;u64 offset,bytes;u32 rows,columns,dtype,reserved;
} __attribute__((packed));
struct mos_native_descriptor_program {
    u32 role,entry,origin,flags;u64 offset,bytes;
    u32 max_sequences,dynamic_shared,reserved[2];
} __attribute__((packed));
struct mos_native_descriptor {
    struct mos_native_descriptor_header header;
    const u8 *data;
};
/* Linux/C compatibility declarations. The implementation and bounds-checked
 * borrowed directory views live in core/src/image.rs. Failed admission
 * leaves output records unchanged. Callers retain immutable directory RAM. */
int mos_native_descriptor_locate(const void *,u64,struct mos_native_descriptor_locator *);
const char *mos_native_descriptor_string(const struct mos_native_descriptor *,u32);
int mos_native_descriptor_tensor(const struct mos_native_descriptor *,u32,struct mos_native_tensor_source *);
int mos_native_descriptor_program(const struct mos_native_descriptor *,u32,struct mos_native_program_source *);
int mos_native_descriptor_parse(const void *,u64,const struct mos_native_model_header *,struct mos_native_descriptor *);
int mos_native_descriptor_qwen(const struct mos_native_descriptor *);
#endif
