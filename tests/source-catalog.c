/* SPDX-License-Identifier: MIT */
/* Real producer/consumer metadata ABI only; no source payload or DMA. */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "serve/offload/catalog.c"
int main(int argc,char **argv)
{
 assert(argc==2);FILE *f=fopen(argv[1],"rb");assert(f);
 assert(!fseek(f,0,SEEK_END));long size=ftell(f);assert(size>0);rewind(f);
 void *data=malloc(size);assert(data&&fread(data,1,size,f)==(size_t)size);fclose(f);
 const struct mos_source_catalog *view=NULL;
 assert(!mos_source_catalog_validate(data,size,&view));
 assert(view->objects==4101&&view->logical_bytes==(1ULL<<50));
 unsigned char key[16]={0};key[14]=4101>>8;key[15]=4101&255;
 const struct mos_source_object *o=mos_source_object_find(view,key);
 assert(o&&o->kind==1&&o->bytes==(1ULL<<50)&&o->shape[0]==(1ULL<<49));
 const struct mos_source_catalog *before=view;
 assert(mos_source_catalog_validate(data,size-1,&view)<0&&view==before);
 struct mos_source_catalog *header=data;header->objects++;
 assert(mos_source_catalog_validate(data,size,&view)<0&&view==before);header->objects--;
 header->capacity--;
 assert(mos_source_catalog_validate(data,size,&view)<0&&view==before);
 free(data);return 0;
}
