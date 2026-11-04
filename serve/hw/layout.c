/* SPDX-License-Identifier: MIT */
/* Compile against the exact stock SDK to decode pointer-free audit payloads. */
#include <stddef.h>
#include <stdio.h>
#include "nvtypes.h"
#include "nvos.h"
#include "alloc/alloc_channel.h"
#include "uvm_linux_ioctl.h"
#define BEGIN(name,type) printf("\"%s\":{\"__size\":%zu",name,sizeof(type))
#define FIELD(type,name) printf(",\"%s\":[%zu,%zu]",#name,offsetof(type,name),sizeof(((type*)0)->name))
#define END() printf("}")
int main(void){
 puts("{");BEGIN("memory",NV_MEMORY_ALLOCATION_PARAMS);
 FIELD(NV_MEMORY_ALLOCATION_PARAMS,flags);FIELD(NV_MEMORY_ALLOCATION_PARAMS,attr);FIELD(NV_MEMORY_ALLOCATION_PARAMS,attr2);FIELD(NV_MEMORY_ALLOCATION_PARAMS,format);FIELD(NV_MEMORY_ALLOCATION_PARAMS,rangeLo);FIELD(NV_MEMORY_ALLOCATION_PARAMS,rangeHi);FIELD(NV_MEMORY_ALLOCATION_PARAMS,size);FIELD(NV_MEMORY_ALLOCATION_PARAMS,alignment);FIELD(NV_MEMORY_ALLOCATION_PARAMS,offset);END();
 puts(",");BEGIN("channel",NV_CHANNEL_ALLOC_PARAMS);
 FIELD(NV_CHANNEL_ALLOC_PARAMS,gpFifoEntries);FIELD(NV_CHANNEL_ALLOC_PARAMS,flags);FIELD(NV_CHANNEL_ALLOC_PARAMS,hContextShare);FIELD(NV_CHANNEL_ALLOC_PARAMS,hVASpace);FIELD(NV_CHANNEL_ALLOC_PARAMS,hHandleVASpace);FIELD(NV_CHANNEL_ALLOC_PARAMS,engineType);FIELD(NV_CHANNEL_ALLOC_PARAMS,cid);FIELD(NV_CHANNEL_ALLOC_PARAMS,hPhysChannelGroup);FIELD(NV_CHANNEL_ALLOC_PARAMS,internalFlags);END();
 puts(",");BEGIN("group",NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS);
 FIELD(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS,hVASpace);FIELD(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS,engineType);FIELD(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS,internalFlags);END();
 puts(",");BEGIN("uvm",UVM_MAP_EXTERNAL_ALLOCATION_PARAMS);
 FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,base);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,length);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,offset);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,hClient);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,hMemory);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,gpuAttributesCount);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,perGpuAttributes);FIELD(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS,rmStatus);END();
 puts(",");BEGIN("attributes",UvmGpuMappingAttributes);
 FIELD(UvmGpuMappingAttributes,gpuMappingType);FIELD(UvmGpuMappingAttributes,gpuCachingType);FIELD(UvmGpuMappingAttributes,gpuFormatType);FIELD(UvmGpuMappingAttributes,gpuElementBits);FIELD(UvmGpuMappingAttributes,gpuCompressionType);END();
 puts("}");return 0;
}
