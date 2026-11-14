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
static inline bool mos_native_descriptor_extent(u64 at,u64 bytes,u64 lo,u64 hi) {
    return bytes && lo<=hi && at>=lo && at<=hi && bytes<=hi-at;
}
/* Do not probe a foreign model using compiled expected bytes. Establish the
 * on-disk directory's range before allocating or issuing its first read. */
static inline int mos_native_descriptor_locate(const void *page,u64 disk_bytes,
    struct mos_native_descriptor_locator *out)
{
    if(!page || !out)return -22;
    struct mos_native_model_header h;memcpy(&h,page,sizeof(h));
    if(memcmp(h.magic,"MOSNAT01",8))return -22;
    if(h.version==2)return -95; /* explicit legacy compatibility, not a guess */
    if(h.version!=3 || h.header_bytes!=4096 || h.bytes!=disk_bytes ||
       disk_bytes&4095 || !h.tensors || !h.programs ||
       h.weights_offset<4096 || h.weights_offset&4095 ||
       h.rope_offset&4095 || h.programs_offset&4095 ||
       !mos_native_descriptor_extent(h.weights_offset,h.weights_bytes,4096,h.rope_offset) ||
       !mos_native_descriptor_extent(h.rope_offset,h.rope_bytes,h.rope_offset,h.programs_offset) ||
       !mos_native_descriptor_extent(h.programs_offset,h.programs_bytes,h.programs_offset,h.bytes))return -22;
    for(unsigned i=0;i<32;i++)if(h.reserved_weights[i] || h.reserved_rope[i] ||
        h.reserved_programs[i] || h.reserved_numerical[i])return -22;
    struct mos_native_descriptor_locator d;memcpy(&d,(const u8 *)page+sizeof(h),sizeof(d));
    u64 end=h.programs_offset+h.programs_bytes;
    if(end>~0ULL-4095)return -22;
    if(memcmp(d.magic,"MOSDESC1",8) || d.version!=1 || d.reserved ||
       d.offset!=((end+4095)&~4095ULL) || d.bytes<sizeof(struct mos_native_descriptor_header) ||
       (u64)sizeof(struct mos_native_descriptor_header)+(u64)h.tensors*sizeof(struct mos_native_descriptor_tensor)+
           (u64)h.programs*sizeof(struct mos_native_descriptor_program)>=d.bytes ||
       d.bytes>~0U || !mos_native_descriptor_extent(d.offset,d.bytes,d.offset,h.bytes) ||
       h.bytes-d.offset-d.bytes>=4096)return -22;
    *out=d;return 0;
}
static inline const char *mos_native_descriptor_string(const struct mos_native_descriptor *d,u32 at) {
    if(!at || at<d->header.strings || at>=d->header.bytes || !d->data[at])return NULL;
    const char *s=(const char *)d->data+at;
    return memchr(s,0,d->header.bytes-at)?s:NULL;
}
static inline int mos_native_descriptor_tensor(const struct mos_native_descriptor *d,u32 index,
    struct mos_native_tensor_source *out)
{
    if(!d || !out || index>=d->header.tensor_count)return -22;
    struct mos_native_descriptor_tensor t;
    memcpy(&t,d->data+d->header.tensors+(u64)index*sizeof(t),sizeof(t));
    const char *name=mos_native_descriptor_string(d,t.name);if(!name)return -22;
    *out=(struct mos_native_tensor_source){name,t.offset,t.bytes,t.rows,t.columns,t.dtype};return 0;
}
static inline int mos_native_descriptor_program(const struct mos_native_descriptor *d,u32 index,
    struct mos_native_program_source *out)
{
    if(!d || !out || index>=d->header.program_count)return -22;
    struct mos_native_descriptor_program p;
    memcpy(&p,d->data+d->header.programs+(u64)index*sizeof(p),sizeof(p));
    const char *role=mos_native_descriptor_string(d,p.role),*entry=mos_native_descriptor_string(d,p.entry);
    const char *origin=p.origin?mos_native_descriptor_string(d,p.origin):NULL;
    if(!role || !entry || (p.origin && !origin))return -22;
    *out=(struct mos_native_program_source){role,entry,p.offset,p.bytes,p.max_sequences,
        p.dynamic_shared,p.flags&1,origin};return 0;
}
static inline int mos_native_descriptor_parse(const void *data,u64 bytes,
    const struct mos_native_model_header *image,struct mos_native_descriptor *out)
{
    if(!data || !image || !out || bytes<sizeof(struct mos_native_descriptor_header))return -22;
    struct mos_native_descriptor d={.data=data};memcpy(&d.header,data,sizeof(d.header));
    const struct mos_native_descriptor_header *h=&d.header;
    if(memcmp(h->magic,"MOSNDS01",8) || h->version!=1 || h->header_bytes!=sizeof(*h) ||
       h->bytes!=bytes || bytes>~0U || !h->key || h->family>1 ||
       !h->layers || !h->hidden || !h->intermediate || !h->query_heads || !h->kv_heads ||
       h->query_heads%h->kv_heads || !h->head_dim || !h->vocab ||
       !h->epsilon_bits || h->epsilon_bits>>31 || (h->epsilon_bits&0x7f800000)==0x7f800000 ||
       h->sequence<2 || !h->output || h->output>=h->sequence || !h->batch || !h->rows ||
       h->kv_slots<17 || (h->kv_slots-1)%16 ||
       h->attention_backend!=h->family+1 || h->attention_backend!=image->attention_backend ||
       !h->attention_maximum || h->attention_maximum!=image->attention_maximum ||
       h->tensor_count!=image->tensors || h->program_count!=image->programs ||
       !h->tensor_count || !h->program_count || h->tensors!=sizeof(*h) ||
       h->programs!=(u64)h->tensors+(u64)h->tensor_count*sizeof(struct mos_native_descriptor_tensor) ||
       h->strings!=(u64)h->programs+(u64)h->program_count*sizeof(struct mos_native_descriptor_program) ||
       h->strings>=bytes || d.data[h->strings] || !mos_native_descriptor_string(&d,h->name))return -22;
    if(image->weights_offset>image->rope_offset || image->rope_offset>image->programs_offset ||
       image->programs_offset>image->bytes || image->programs_bytes>image->bytes-image->programs_offset ||
       image->rope_bytes>image->programs_offset-image->rope_offset ||
       image->weights_bytes>image->rope_offset-image->weights_offset)return -22;
    for(u32 i=0;i<h->tensor_count;i++) {
        struct mos_native_descriptor_tensor t;
        memcpy(&t,d.data+h->tensors+(u64)i*sizeof(t),sizeof(t));
        const char *name=mos_native_descriptor_string(&d,t.name);
        u32 width=t.dtype==0?2:t.dtype==1?4:0;
        if(!name || t.flags || t.reserved || !t.rows || !t.columns || !width ||
           (u64)t.rows*t.columns>~0ULL/width || t.bytes!=(u64)t.rows*t.columns*width ||
           !(mos_native_descriptor_extent(t.offset,t.bytes,image->weights_offset,image->weights_offset+image->weights_bytes) ||
             mos_native_descriptor_extent(t.offset,t.bytes,image->rope_offset,image->rope_offset+image->rope_bytes)))return -22;
        for(u32 j=0;j<i;j++) {
            struct mos_native_descriptor_tensor previous;
            memcpy(&previous,d.data+h->tensors+(u64)j*sizeof(previous),sizeof(previous));
            if(!strcmp(name,(const char *)d.data+previous.name))return -22;
        }
    }
    for(u32 i=0;i<h->program_count;i++) {
        struct mos_native_descriptor_program p;
        memcpy(&p,d.data+h->programs+(u64)i*sizeof(p),sizeof(p));
        struct mos_native_program_source row;
        if(mos_native_descriptor_program(&d,i,&row) || p.flags&~1U || p.reserved[0] || p.reserved[1] ||
           !mos_native_descriptor_extent(p.offset,p.bytes,image->programs_offset,image->programs_offset+image->programs_bytes))return -22;
        for(u32 j=0;j<i;j++) {
            struct mos_native_descriptor_program previous;
            memcpy(&previous,d.data+h->programs+(u64)j*sizeof(previous),sizeof(previous));
            if(!strcmp(row.role,(const char *)d.data+previous.role))return -22;
        }
    }
    *out=d;return 0;
}
#endif
