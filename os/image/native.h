/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IMAGE_NATIVE_ABI_H
#define MODELOS_IMAGE_NATIVE_ABI_H
#ifndef __KERNEL__
#include <stdbool.h>
#endif
/* Include after the platform's u8/u32/u64 types. These declarations belong
 * to Image; callers retain all directory bytes until Instance retirement. */
/* Input byte offsets, never GPU addresses. Include after u8/u32/u64 types. */
struct mos_native_model_header {
    u8 magic[8];
    u32 version, header_bytes;
    u64 bytes, weights_offset, weights_bytes, rope_offset, rope_bytes;
    u64 programs_offset, programs_bytes;
    u8 reserved_weights[32], reserved_rope[32], reserved_programs[32];
    u32 tensors, programs;
    u32 attention_backend, attention_maximum; /* 1=Triton, source split policy */
    u8 reserved_numerical[32];
} __attribute__((packed));
struct mos_native_tensor_source {
    const char *name;
    u64 offset, bytes;
    u32 rows, columns, dtype; /* 0=BF16,1=F32 */
};
struct mos_native_program_source {
    const char *role, *entry;
    u64 offset, bytes;
    u32 max_sequences, dynamic_shared, function_only;
    const char *origin; /* original module/file identity; NULL for legacy inputs */
};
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
 * borrowed directory views live in os/image/mod.rs. Failed admission
 * leaves output records unchanged. Callers retain immutable directory RAM. */
int mos_native_descriptor_locate(const void *,u64,struct mos_native_descriptor_locator *);
const char *mos_native_descriptor_string(const struct mos_native_descriptor *,u32);
int mos_native_descriptor_tensor(const struct mos_native_descriptor *,u32,struct mos_native_tensor_source *);
int mos_native_descriptor_program(const struct mos_native_descriptor *,u32,struct mos_native_program_source *);
int mos_native_descriptor_parse(const void *,u64,const struct mos_native_model_header *,struct mos_native_descriptor *);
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

/* Decoded tables borrow strings in the immutable directory. Only this tail
 * is mutable; source bytes, table backing and output must remain disjoint. */
struct mos_image_native_tables {
 const struct mos_native_tensor_source *tensors;
 const struct mos_native_program_source *programs;
 const char *name;
};
u64 mos_image_native_storage(u64,u32,u32);
int mos_image_native_bind(const struct mos_native_descriptor *,void *,u64,
 struct mos_image_native_tables *);
#endif
