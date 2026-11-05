/* SPDX-License-Identifier: MIT */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>
#include "nvtypes.h"
#include "nvos.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "class/cl0000.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
static int fd;static NvHandle root;
static NvU64 now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return(NvU64)t.tv_sec*1000000000+t.tv_nsec;}
static NV_STATUS alloc(NvHandle parent,NvHandle*h,NvU32 cls,void*p,NvU32 size){
 static NvHandle next=0x8000;NVOS64_PARAMETERS a={.hRoot=root,.hObjectParent=parent,.hObjectNew=root?next++:0,.hClass=cls,.pAllocParms=p,.paramsSize=size};
 if(ioctl(fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_ALLOC,NVOS64_PARAMETERS),&a))return 0xffff0001;
 if(!a.status)*h=a.hObjectNew;return a.status;
}
static NV_STATUS control(NvHandle h,NvU32 cmd,void*p,NvU32 size){NVOS54_PARAMETERS a={.hClient=root,.hObject=h,.cmd=cmd,.params=p,.paramsSize=size};if(ioctl(fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_CONTROL,NVOS54_PARAMETERS),&a))return 0xffff0002;return a.status;}
static NV_STATUS rm_map(NVOS46_PARAMETERS*p){if(ioctl(fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_MAP_MEMORY_DMA,NVOS46_PARAMETERS),p))return 0xffff0003;return p->status;}
static NV_STATUS rm_unmap(NVOS47_PARAMETERS*p){if(ioctl(fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_UNMAP_MEMORY_DMA,NVOS47_PARAMETERS),p))return 0xffff0004;return p->status;}
#define HW_ALLOC(parent,h,cls,p,size) alloc(parent,h,cls,p,size)
#define HW_MAP(p) rm_map(p)
#define HW_UNMAP(p) rm_unmap(p)
#define HW_CONTROL(h,cmd,p,size) control(h,cmd,p,size)
#define HW_NOW() now()
#define HW_LOG(...) printf(__VA_ARGS__)
#define HW_ARRAY(n) calloc(n,sizeof(NvU64))
#define HW_FREE(p) free(p)
#include "remap-rm.h"
#define TRY(label,expr) do{NV_STATUS s=(expr);if(s){printf("HW_REMAP_INIT stage=%s status=%x\n",label,s);return 1;}}while(0)
int main(int argc,char**argv){
 void*cuda=dlopen("libcuda.so.1",RTLD_NOW);int(*init)(unsigned)=cuda?dlsym(cuda,"cuInit"):NULL;if(!init||init(0))return 4;
 fd=open("/dev/nvidiactl",O_RDWR);if(fd<0)return 2;
 NvHandle device=0,sub=0;NV0000_CTRL_GPU_GET_ATTACHED_IDS_PARAMS ids;memset(&ids,0xff,sizeof(ids));
 TRY("root",alloc(0,&root,NV01_ROOT_USER,&root,sizeof(root)));
 TRY("ids",control(root,NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS,&ids,sizeof(ids)));
 if(ids.gpuIds[0]==0xffffffffU)return 3;
 NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS info={.gpuId=ids.gpuIds[0]};TRY("id-info",control(root,NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,&info,sizeof(info)));
 NV0080_ALLOC_PARAMETERS dev={.deviceId=info.deviceInstance,.hClientShare=root,.vaMode=NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES};
 TRY("device",alloc(root,&device,NV01_DEVICE_0,&dev,sizeof(dev)));
 NV2080_ALLOC_PARAMETERS subparams={.subDeviceId=info.subDeviceInstance};TRY("sub",alloc(device,&sub,NV20_SUBDEVICE_0,&subparams,sizeof(subparams)));
 NV2080_CTRL_GPU_GET_INFO_V2_PARAMS owner={.gpuInfoListSize=1};owner.gpuInfoList[0].index=NV2080_CTRL_GPU_INFO_INDEX_SPLIT_VAS_MGMT_SERVER_CLIENT_RM;
 NV_STATUS owner_status=control(sub,NV2080_CTRL_CMD_GPU_GET_INFO_V2,&owner,sizeof(owner));
 printf("HW_REMAP_OWNER status=%x split_vas=%u\n",owner_status,owner.gpuInfoList[0].data);
 if(argc>1){close(fd);return owner_status?1:0;}
 NV_STATUS status=hw_remap_rm(NULL,root,device,sub);printf("HW_REMAP_END status=%x\n",status);close(fd);return status?1:0;
}
