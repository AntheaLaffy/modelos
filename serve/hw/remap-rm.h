/* SPDX-License-Identifier: MIT
 * Scratch allocations only, quiescent GPU. Shared by userspace and the private
 * CPL0 audit TU; no inference/GPU kernels or production policy modifications.
 * Including TU supplies HW_ALLOC, HW_MAP, HW_UNMAP, HW_CONTROL, HW_NOW, HW_LOG.
 */
#include "class/cl0070.h"
#include "class/cl90f1.h"
#include "ctrl/ctrl2080/ctrl2080fb.h"
#define HW_N 200
static void hw_sort(NvU64*a){for(unsigned i=1;i<HW_N;i++){NvU64 x=a[i];unsigned j=i;while(j&&a[j-1]>x){a[j]=a[j-1];j--;}a[j]=x;}}
static NV_STATUS hw_remap_rm(void*opaque,NvHandle client,NvHandle device,NvHandle sub)
{
 NV_VASPACE_ALLOCATION_PARAMETERS va={0};NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS vm={0};
 NvHandle vas=0,virt=0;NV_STATUS st;
 va.vaBase=0x1000;va.vaSize=(1ULL<<47)-0x1000;
 st=HW_ALLOC(device,&vas,FERMI_VASPACE_A,&va,sizeof(va));if(st)return st;
 vm.hVASpace=vas;vm.offset=0x1000;vm.limit=(1ULL<<47)-1;
 st=HW_ALLOC(device,&virt,NV01_MEMORY_VIRTUAL,&vm,sizeof(vm));if(st)return st;
 HW_LOG("HW_REMAP_VAS base=%llu size=%llu offset=%llu limit=%llu big_page=%u\n",va.vaBase,va.vaSize,vm.offset,vm.limit,va.bigPageSize);
 NvU64*scratch=HW_ARRAY(4*HW_N);if(!scratch)return 0x51;
 for(unsigned which=0;which<3;which++){
  const NvU64 bytes[]={4096,65536,2097152};const NvU32 attrs[]={1,2,3};const NvU32 map_page[]={1,2,4};
  NvHandle mem[2]={0};NV_MEMORY_ALLOCATION_PARAMS p={0};NVOS46_PARAMETERS map={0};NVOS47_PARAMETERS unmap={0};
  NvU64*totals=scratch,*maps=scratch+HW_N,*unmaps=scratch+2*HW_N,*commits=scratch+3*HW_N;unsigned count=0,active=0;
  NV2080_CTRL_GMMU_COMMIT_TLB_INVALIDATE_PARAMS flush={.gfid=0,.invalidateAll=1};
  p.owner=client;p.type=NVOS32_TYPE_IMAGE;p.size=2097152;p.attr=attrs[which]<<23;
  if(which==2)p.attr2=0; /* default huge page is 2MiB */
  st=HW_ALLOC(device,&mem[0],0x40,&p,sizeof(p));
  if(!st){p.size=2097152;st=HW_ALLOC(device,&mem[1],0x40,&p,sizeof(p));}
  if(st){HW_LOG("HW_REMAP_RM page=%llu stage=alloc status=%x\n",bytes[which],st);continue;}
  map.hClient=client;map.hDevice=device;map.hDma=virt;map.hMemory=mem[0];map.length=bytes[which];map.dmaOffset=0;
  map.flags=map_page[which]<<8;st=HW_MAP(&map);
  if(st){HW_LOG("HW_REMAP_RM page=%llu stage=map status=%x attr=%x attr2=%x\n",bytes[which],st,p.attr,p.attr2);continue;}
  map.flags|=1U<<15; /* retain the VA chosen by this RM heap */
  NV_STATUS flush_status=HW_CONTROL(sub,NV2080_CTRL_CMD_GMMU_COMMIT_TLB_INVALIDATE,&flush,sizeof(flush));
  unmap.hClient=client;unmap.hDevice=device;unmap.hDma=virt;unmap.dmaOffset=map.dmaOffset;unmap.size=bytes[which];
  for(unsigned i=0;i<HW_N+8;i++){
   unmap.hMemory=mem[active];NvU64 t=HW_NOW();st=HW_UNMAP(&unmap);NvU64 a=HW_NOW();if(st)break;
   active^=1;map.hMemory=mem[active];st=HW_MAP(&map);NvU64 b=HW_NOW();if(st)break;
   if(!flush_status)st=HW_CONTROL(sub,NV2080_CTRL_CMD_GMMU_COMMIT_TLB_INVALIDATE,&flush,sizeof(flush));
   NvU64 end=HW_NOW();if(st)break;
   if(i>=8){totals[count]=end-t;unmaps[count]=a-t;maps[count]=b-a;commits[count]=end-b;count++;}
  }
  if(count==HW_N){
   hw_sort(totals);hw_sort(maps);hw_sort(unmaps);hw_sort(commits);
   HW_LOG("HW_REMAP_RM page=%llu stage=complete status=0 samples=%u median_ns=%llu p99_ns=%llu map_median_ns=%llu unmap_median_ns=%llu commit_status=%x commit_median_ns=%llu attr=%x attr2=%x\n",bytes[which],count,totals[HW_N/2],totals[HW_N*99/100],maps[HW_N/2],unmaps[HW_N/2],flush_status,commits[HW_N/2],p.attr,p.attr2);
  }else HW_LOG("HW_REMAP_RM page=%llu stage=loop status=%x samples=%u\n",bytes[which],st,count);
  unmap.hMemory=mem[active];HW_UNMAP(&unmap);
 }
 HW_FREE(scratch);return 0;
}
