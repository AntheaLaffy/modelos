/* SPDX-License-Identifier: MIT */
/* Included in the canonical Image TU, after its platform string primitives. */
#include "catalog.h"
static int source_nonzero(const unsigned char *p,unsigned n)
{ unsigned char value=0;for(unsigned i=0;i<n;i++)value|=p[i];return value!=0; }
static int source_tensor_size(const struct mos_source_object *o)
{
 mos_u64 elements=1;unsigned block,size;
 switch(o->dtype){
 case 0:block=1;size=4;break;
 case 1:case 30:block=1;size=2;break;
 case 8:block=32;size=34;break;
 case 12:block=256;size=144;break;
 case 13:block=256;size=176;break;
 case 14:block=256;size=210;break;
 case 18:block=256;size=98;break;
 case 20:block=32;size=18;break;
 case 21:block=256;size=110;break;
 case 22:block=256;size=82;break;
 case 23:block=256;size=136;break;
 case 42:block=64;size=18;break;
 default:return -22;
 }
 if(!o->shape[0]||o->shape[0]%block)return -22;
 int padding=0;
 for(unsigned i=0;i<4;i++){
  if(!o->shape[i]){padding=1;continue;}
  if(padding||elements>~(mos_u64)0/o->shape[i])return -22;
  elements*=o->shape[i];
 }
 elements/=block;
 return elements>~(mos_u64)0/size||elements*size!=o->bytes?-22:0;
}
int mos_source_catalog_validate(const void *input,mos_u64 bytes,const struct mos_source_catalog **out)
{
 _Static_assert(sizeof(struct mos_source_catalog)==128,"catalog ABI");
 _Static_assert(sizeof(struct mos_source_object)==80,"object source ABI");
 _Static_assert(sizeof(struct mos_disk_extent)==24,"source extent ABI");
 if(!input||!out||(unsigned long)input%8||bytes<128)return -22;
 const struct mos_source_catalog *h=input;
 if(memcmp(h->magic,"MOSCAT01",8)||h->version!=1||h->header_bytes!=128||h->bytes!=bytes||
    !h->capacity||!h->logical_bytes||h->logical_bytes>((mos_u64)1<<48)||
    !h->extents||h->extents>8192||!h->objects||h->objects>4096||
    h->extents_offset!=128||h->objects_offset!=128+(mos_u64)h->extents*24||
    h->objects_offset>bytes||(mos_u64)h->objects*80!=bytes-h->objects_offset||
    !source_nonzero(h->disk_sha256,32)||!source_nonzero(h->body_sha256,32))return -22;
 const unsigned char *base=input;
 const struct mos_disk_extent *e=(const void *)(base+h->extents_offset);
 mos_u64 end=0;
 for(unsigned i=0;i<h->extents;i++){
  if(e[i].logical!=end||!e[i].bytes||e[i].bytes>h->logical_bytes-end||
     e[i].physical>h->capacity||e[i].bytes>h->capacity-e[i].physical)return -22;
  end+=e[i].bytes;
 }
 if(end!=h->logical_bytes)return -22;
 const struct mos_source_object *o=(const void *)(base+h->objects_offset);
 for(unsigned i=0;i<h->objects;i++){
  if(!source_nonzero(o[i].key,16)||!o[i].source||o[i].reserved||
     (i&&memcmp(o[i-1].key,o[i].key,16)>=0)||!o[i].bytes||
     o[i].logical>h->logical_bytes||o[i].bytes>h->logical_bytes-o[i].logical)return -22;
  if(o[i].kind==1){if(source_tensor_size(&o[i]))return -22;}
  else if(o[i].kind!=2||o[i].dtype!=0xffffffffU||o[i].shape[0]!=o[i].bytes||
          o[i].shape[1]||o[i].shape[2]||o[i].shape[3])return -22;
 }
 *out=h;return 0;
}
const struct mos_source_object *mos_source_object_find(const struct mos_source_catalog *h,const unsigned char key[16])
{
 if(!h||!key)return 0;
 const struct mos_source_object *objects=(const void *)((const unsigned char *)h+h->objects_offset);
 unsigned lo=0,hi=h->objects;
 while(lo<hi){unsigned mid=lo+(hi-lo)/2;int c=memcmp(objects[mid].key,key,16);
  if(c<0)lo=mid+1;else if(c>0)hi=mid;else return &objects[mid];}
 return 0;
}
int mos_source_expert_parts(const struct mos_source_object *const tensors[3],
    const struct mos_strata_expert_format *f,mos_u32 expert,struct mos_source_expert_part out[3])
{
 if(!tensors||!f||!out||!f->n_embd||!f->n_ff||!f->up_offset||
    f->up_offset>~(mos_u64)0/2||f->down_offset!=2*f->up_offset||
    f->blob_bytes<=f->down_offset||f->tail_offset||f->hadamard||
    f->gu_row>~(mos_u64)0/f->n_ff||f->up_offset!=f->gu_row*f->n_ff||
    f->down_row>~(mos_u64)0/f->n_embd||f->blob_bytes-f->down_offset!=f->down_row*f->n_embd)return -22;
 const mos_u64 count[3]={f->up_offset,f->up_offset,f->blob_bytes-f->down_offset};
 const mos_u64 destination[3]={0,f->up_offset,f->down_offset};
 struct mos_source_expert_part parts[3];mos_u64 experts=0;
 for(unsigned r=0;r<3;r++){
  const struct mos_source_object *o=tensors[r];
  if(!o||o->kind!=1||source_tensor_size(o)||o->shape[3]||!o->shape[2]||
     expert>=o->shape[2]||(experts&&experts!=o->shape[2])||
     o->dtype!=(r<2?f->gu_type:f->down_type)||
     o->shape[0]!=(r<2?f->n_embd:f->n_ff)||o->shape[1]!=(r<2?f->n_ff:f->n_embd)||
     o->bytes/o->shape[2]!=count[r]||o->bytes%o->shape[2]||
     o->logical>~(mos_u64)0-o->bytes)return -22;
  experts=o->shape[2];
  parts[r]=(struct mos_source_expert_part){o->logical+(mos_u64)expert*count[r],count[r],destination[r]};
 }
 memcpy(out,parts,sizeof(parts));return 0;
}
