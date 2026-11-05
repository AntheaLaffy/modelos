// SPDX-License-Identifier: MIT
/* Appended to the existing RM recorder at image-build time. */
#include "nv-unix-nvos-params-wrappers.h"
#include <time.h>

static uint64_t image_time_ns(void)
{
    if(!getenv("MODELOS_IMAGE_TIMING"))return 0;
    struct timespec now;clock_gettime(CLOCK_MONOTONIC,&now);
    return (uint64_t)now.tv_sec*1000000000ULL+now.tv_nsec;
}

static unsigned char image_log_buffer[1024*1024];
static size_t image_log_bytes;
struct image_bar_read {const void *source;unsigned char *target;size_t bytes;int status;};
static void *image_bar_read(void *argument)
{
    struct image_bar_read *read=argument;
    /* Probe state is already TLS in the original recorder. These threads
     * only call its existing fault-checked libc copy; no GPU work is posted. */
    inside=1;read->status=probe_page(read->target,read->source,read->bytes);return NULL;
}
static int image_bar_stage(const void *source,size_t bytes)
{
    const char *setting=getenv("MODELOS_IMAGE_BAR_READERS");
    unsigned readers=setting?strtoul(setting,NULL,10):1;
    if(readers<2 || readers>8 || bytes>64*1024*1024)return -EINVAL;
    if(!image_bar_staging){image_bar_staging=malloc(64*1024*1024);if(!image_bar_staging)return -ENOMEM;}
    pthread_t threads[8];unsigned started[8]={0};struct image_bar_read work[8];
    size_t stride=((bytes+readers-1)/readers+4095)&~4095ULL;
    for(unsigned i=0;i<readers;i++){
        size_t offset=i*stride,count=offset<bytes?(bytes-offset<stride?bytes-offset:stride):0;
        work[i]=(struct image_bar_read){(const char *)source+offset,image_bar_staging+offset,count,0};
        if(!count)continue;
        if(!pthread_create(&threads[i],NULL,image_bar_read,&work[i]))started[i]=1;
        else work[i].status=probe_page(work[i].target,work[i].source,count);
    }
    int status=0;
    for(unsigned i=0;i<readers;i++){
        if(started[i])pthread_join(threads[i],NULL);
        if(work[i].status)status=work[i].status;
    }
    /* Any failed large probe falls back to the original page-by-page path,
     * retaining its exact gaps and all independently readable pages. */
    return status;
}
static void image_flush(void)
{
    if(image_log_bytes){uint64_t start=image_time_ns();write_all(image_log_buffer,image_log_bytes);image_log_bytes=0;if(start)image_io_ns+=image_time_ns()-start;}
}
static void image_record(const struct record *record,const void *data)
{
    if(image_detached)return;
    size_t bytes=sizeof(*record)+record->size;
    if(bytes>sizeof(image_log_buffer)){image_flush();write_all(record,sizeof(*record));if(record->size)write_all(data,record->size);return;}
    if(image_log_bytes+bytes>sizeof(image_log_buffer))image_flush();
    memcpy(image_log_buffer+image_log_bytes,record,sizeof(*record));image_log_bytes+=sizeof(*record);
    if(record->size){memcpy(image_log_buffer+image_log_bytes,data,record->size);image_log_bytes+=record->size;}
}

static int image_sigaction_real(int sig,const struct sigaction *action,struct sigaction *previous)
{
    static int (*next)(int,const struct sigaction *,struct sigaction *);
    if(!next)next=dlsym(RTLD_NEXT,"sigaction");
    return next(sig,action,previous);
}

/* Python/engine fault handlers can be installed after CUDA maps USERMODE.
 * Keep the write trap installed and chain the application's current handler;
 * otherwise a normal doorbell store becomes an application-fatal SIGSEGV. */
int sigaction(int sig,const struct sigaction *action,struct sigaction *previous)
{
    if(image_detached)return image_sigaction_real(sig,action,previous);
    struct sigaction current,*downstream=NULL;
    if(sig==SIGSEGV)downstream=&saved_segv;
    else if(sig==SIGBUS)downstream=&saved_bus;
    else if(sig==SIGTRAP)downstream=&saved_trap;
    if(downstream && action && action->sa_sigaction!=fault && action->sa_sigaction!=trap){
        image_sigaction_real(sig,NULL,&current);
        if(current.sa_sigaction==fault || current.sa_sigaction==trap){
            if(previous)*previous=*downstream;
            *downstream=*action;
            return 0;
        }
    }
    return image_sigaction_real(sig,action,previous);
}

/* Called once with the compiler worker quiescent, before its Linux TCP control.
 * Keep the original CUDA objects alive, but remove traps and logging entirely. */
int l1_image_detach(void)
{
    inside=1;pthread_mutex_lock(&lock);
    flush_stores();image_flush();
    for(unsigned i=0;i<8192;i++)if(maps[i].p && (maps[i].prot&PROT_WRITE)){
        if(syscall(SYS_mprotect,maps[i].p,maps[i].size,maps[i].prot)){
            pthread_mutex_unlock(&lock);inside=0;return -errno;
        }
    }
    struct sigaction current;
    image_sigaction_real(SIGSEGV,NULL,&current);
    if(current.sa_sigaction==fault)image_sigaction_real(SIGSEGV,&saved_segv,NULL);
    image_sigaction_real(SIGBUS,NULL,&current);
    if(current.sa_sigaction==fault)image_sigaction_real(SIGBUS,&saved_bus,NULL);
    image_sigaction_real(SIGTRAP,NULL,&current);
    if(current.sa_sigaction==trap)image_sigaction_real(SIGTRAP,&saved_trap,NULL);
    image_detached=1;
    if(sink>=0){syscall(SYS_close,sink);sink=-1;}
    pthread_mutex_unlock(&lock);inside=0;return 0;
}

typedef void (*image_signal_handler)(int);
image_signal_handler signal(int sig,image_signal_handler handler)
{
    if(sig==SIGSEGV || sig==SIGBUS || sig==SIGTRAP){
        struct sigaction action={.sa_handler=handler,.sa_flags=SA_RESTART},previous;
        sigemptyset(&action.sa_mask);sigaddset(&action.sa_mask,sig);
        return sigaction(sig,&action,&previous)?SIG_ERR:previous.sa_handler;
    }
    static image_signal_handler (*next)(int,image_signal_handler);
    if(!next)next=dlsym(RTLD_NEXT,"signal");
    return next(sig,handler);
}
struct image_allocation {
    unsigned active, mapped;
    int control_fd;
    NvHandle client, device, memory;
    NvU32 cls;
    NV_MEMORY_ALLOCATION_PARAMS params;
    uint64_t mirror;
};
static struct image_allocation image_allocations[8192];
static unsigned image_allocation_count;
struct image_gpu_mapping { NvU64 va, bytes, offset; NvHandle client,memory; NvU32 kind,reserved; };
static struct image_gpu_mapping image_gpu_maps[16384];
static unsigned image_gpu_map_count;
static __thread unsigned image_auxiliary;
/* Builder preparation may instantiate/warm existing CUDA graphs. Preserve RM
 * resources, but omit those warmup publications from the replay program. The
 * next full checkpoint reestablishes page images and hardware queue cursors. */
int l1_image_auxiliary(unsigned begin)
{
    inside=1;pthread_mutex_lock(&lock);
    flush_stores();
    /* Value 2 retains the actual preparation publications in the raw capture,
     * unlike the observer's own auxiliary DMA (value 1). */
    event(39,next_seq(),begin?2:0,0,0,0,0,NULL,0);
    pthread_mutex_unlock(&lock);inside=0;return 0;
}
static struct {int fd;NvHandle memory;} image_pending_maps[8192];
static unsigned image_pending_count;
static unsigned char image_host_maps[8193];
static unsigned char *image_host_previous[8193];
static unsigned char *image_host_dirty[8193];
static struct {NvHandle client,memory;uint64_t view;} image_imports[8192];
static unsigned image_import_count;

/* A running GPFIFO can consume work as soon as GP_PUT is published, before
 * its later MMIO doorbell. Stop the producer before that store, not after it. */
static NvHandle image_map_memory[8193];
static struct {NvHandle channel,memory;NvU64 offset;unsigned active;} image_userds[512];
static unsigned image_userd_count;
static struct {uint64_t map,page,put;NvHandle channel;unsigned active;} image_userd_views[512];
static unsigned image_userd_view_count;
static int image_is_userd(uint64_t address,uint64_t id)
{
 for(unsigned i=0;i<image_userd_view_count;i++)if(image_userd_views[i].active && image_userd_views[i].map==id &&
    address>=image_userd_views[i].page && address<image_userd_views[i].page+4096)return 1;
 return 0;
}
/* Optional compiler acceleration: ordinary CPU-written pages are observed on
 * first write, rather than rereading every unchanged VRAM BAR page at every
 * publication. USERD/doorbell stores retain their original instruction trap.
 * GPU-written bytes remain in full checkpoints, not CPU-write records. */
static void image_host_begin(uint64_t id,void *address,size_t bytes,int prot)
{
 const char *enabled=getenv("MODELOS_IMAGE_DIRTY_HOST");
 if(!enabled || strcmp(enabled,"1") || id>=8193 || ((uintptr_t)address&4095) || (bytes&4095) || prot!=(PROT_READ|PROT_WRITE))return;
 unsigned char *dirty=malloc(bytes/4096);if(!dirty)return;memset(dirty,1,bytes/4096);
 image_host_dirty[id]=dirty;install_handlers();
 if(syscall(SYS_mprotect,address,bytes,PROT_READ)){image_host_dirty[id]=NULL;free(dirty);}
}
static int image_host_write_fault(uint64_t address)
{
 if(image_detached)return 0;
 /* A CPU alias of USERD must still pass through the publication observer. */
 for(unsigned i=0;i<8192;i++)if(maps[i].p && address>=(uintptr_t)maps[i].p && address-(uintptr_t)maps[i].p<maps[i].size && image_is_userd(address,maps[i].id))return 0;
 unsigned found=0;
 for(unsigned i=0;i<8192;i++){
  struct mapping *m=&maps[i];
  if(m->p && m->id<8193 && image_host_dirty[m->id] && address>=(uintptr_t)m->p && address-(uintptr_t)m->p<m->size){
   __atomic_store_n(image_host_dirty[m->id]+(address-(uintptr_t)m->p)/4096,1,__ATOMIC_RELEASE);found=1;
  }
 }
 if(found && syscall(SYS_mprotect,(void *)(uintptr_t)(address&~4095ULL),4096,PROT_READ|PROT_WRITE))_exit(125);
 return found;
}
static void image_protect_userds(void)
{
 if(image_detached)return;
 for(unsigned i=0;i<image_userd_count;i++)if(image_userds[i].active){
  for(unsigned j=0;j<8192;j++)if(maps[j].p && (maps[j].prot&PROT_WRITE) && maps[j].id<8193 &&
    image_map_memory[maps[j].id]==image_userds[i].memory && image_userds[i].offset+4096<=maps[j].size){
   uint64_t page=(uintptr_t)maps[j].p+image_userds[i].offset;
   unsigned found=0;for(unsigned k=0;k<image_userd_view_count;k++)if(image_userd_views[k].active &&
       image_userd_views[k].map==maps[j].id && image_userd_views[k].page==page){found=1;break;}
   if(found)continue;
   if(image_userd_view_count==512){event(9,next_seq(),page,4096,maps[j].id,-1,ENOSPC,NULL,0);continue;}
   if(syscall(SYS_mprotect,(void *)(uintptr_t)page,4096,PROT_READ)){
    event(9,next_seq(),page,4096,maps[j].id,-1,errno,NULL,0);continue;
   }
   image_userd_views[image_userd_view_count++]=(typeof(image_userd_views[0])){maps[j].id,page,page+0x8c,image_userds[i].channel,1};
   event(42,next_seq(),page,maps[j].id,image_userds[i].channel,0,0,&image_userds[i].offset,8);
  }
 }
}

/* Registered host pages and UVM semaphore pools need not have a NVIDIA mmap.
 * This event is a CPU-view observation, deliberately distinct from mmap(5). */
static uint64_t image_cpu_view(uint64_t address,uint64_t bytes)
{
    unsigned i;for(i=0;i<8192;i++)if(!maps[i].p)break;
    if(i==8192 || !address || !bytes){event(9,next_seq(),address,bytes,0,-1,ENOSPC,NULL,0);return 0;}
    uint64_t id=++mapping_id;
    maps[i]=(struct mapping){.p=(void *)(uintptr_t)address,.size=bytes,.prot=PROT_READ|PROT_WRITE,.id=id,
        .hashes=calloc((bytes+4095)/4096,sizeof(uint64_t))};
    struct {int32_t prot,flags,fd,reserved;uint64_t offset;} detail={PROT_READ|PROT_WRITE,0,-1,0,0};
    event(34,next_seq(),address,bytes,id,0,0,&detail,sizeof(detail));
    if(id<sizeof(image_host_maps)){
        image_host_maps[id]=1;image_host_previous[id]=calloc(bytes,1);
    }
    return id;
}

static uint64_t image_hash(const unsigned char *data,unsigned bytes)
{
    uint64_t hash=1469598103934665603ULL,word;
    unsigned i=0;
    for(;i+8<=bytes;i+=8){memcpy(&word,data+i,8);hash=(hash^word)*1099511628211ULL;}
    for(;i<bytes;i++)hash=(hash^data[i])*1099511628211ULL;
    return hash;
}

static void image_check_handlers(uint64_t seq)
{
    if(image_detached)return;
    struct sigaction current;
    image_sigaction_real(SIGSEGV,NULL,&current);
    if(current.sa_sigaction!=fault){
        event(29,seq,(uintptr_t)fault,(uintptr_t)current.sa_sigaction,0,0,0,NULL,0);
        install_handlers();
    }
}

static void image_observe_ioctl(int fd,unsigned long request,unsigned cmd,void *arg,size_t bytes,int result)
{
    if(result || image_detached)return;
    if(request==UVM_ALLOC_SEMAPHORE_POOL && bytes==sizeof(UVM_ALLOC_SEMAPHORE_POOL_PARAMS)){
        UVM_ALLOC_SEMAPHORE_POOL_PARAMS *p=arg;
        if(p->rmStatus==NV_OK){
            uint64_t id=image_cpu_view(p->base,p->length);
            event(33,next_seq(),p->base,p->length,id,0,0,p,sizeof(*p));
            event(31,next_seq(),p->base,p->length,0,0,0,NULL,0);
        }
    }
    if(request==UVM_CREATE_EXTERNAL_RANGE && bytes==sizeof(UVM_CREATE_EXTERNAL_RANGE_PARAMS)){
        UVM_CREATE_EXTERNAL_RANGE_PARAMS *p=arg;
        if(p->rmStatus==NV_OK)event(31,next_seq(),p->base,p->length,0,0,0,NULL,0);
    }
    if(request==UVM_FREE && bytes==sizeof(UVM_FREE_PARAMS)){
        UVM_FREE_PARAMS *p=arg;
        if(p->rmStatus==NV_OK){
            event(30,next_seq(),p->base,0,0,0,0,NULL,0);
            for(unsigned i=0;i<image_gpu_map_count;i++)if(image_gpu_maps[i].va==p->base)image_gpu_maps[i].kind=0;
        }
    }
    if(request==UVM_UNMAP_EXTERNAL && bytes==sizeof(UVM_UNMAP_EXTERNAL_PARAMS)){
        UVM_UNMAP_EXTERNAL_PARAMS *p=arg;
        if(p->rmStatus==NV_OK){
            event(30,next_seq(),p->base,p->length,0,0,0,NULL,0);
            for(unsigned i=0;i<image_gpu_map_count;i++)if(image_gpu_maps[i].va<p->base+p->length && image_gpu_maps[i].va+image_gpu_maps[i].bytes>p->base)image_gpu_maps[i].kind=0;
        }
    }
    if(request==UVM_MAP_EXTERNAL_ALLOCATION && bytes==sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS)){
        UVM_MAP_EXTERNAL_ALLOCATION_PARAMS *p=arg;
        if(p->rmStatus==NV_OK && image_gpu_map_count<16384){
            struct image_gpu_mapping m={p->base,p->length,p->offset,p->hClient,p->hMemory,1,0};
            image_gpu_maps[image_gpu_map_count++]=m;
            event(20,next_seq(),m.va,m.bytes,m.memory,0,0,&m,sizeof(m));
        }
    }
    if(_IOC_TYPE(request)!=NV_IOCTL_MAGIC)return;
    if(cmd==NV_ESC_RM_ALLOC_MEMORY && bytes==sizeof(nv_ioctl_nvos02_parameters_with_fd)){
        nv_ioctl_nvos02_parameters_with_fd *wrapper=arg;NVOS02_PARAMETERS *p=&wrapper->params;
        if(p->status==NV_OK && p->hClass==0x71 && image_import_count<8192){
            uint64_t id=image_cpu_view((uintptr_t)p->pMemory,p->limit+1);
            image_imports[image_import_count++]=(typeof(image_imports[0])){p->hRoot,p->hObjectNew,id};
            event(35,next_seq(),p->hRoot,p->hObjectParent,p->hObjectNew,id,0,p,sizeof(*p));
        }
    }
    if(cmd==NV_ESC_RM_MAP_MEMORY && bytes==sizeof(nv_ioctl_nvos33_parameters_with_fd)){
        nv_ioctl_nvos33_parameters_with_fd *p=arg;
        if(p->params.status==NV_OK && image_pending_count<8192)
            image_pending_maps[image_pending_count++]=(typeof(image_pending_maps[0])){p->fd,p->params.hMemory};
    }
    if(cmd==NV_ESC_RM_MAP_MEMORY_DMA && bytes==sizeof(NVOS46_PARAMETERS)){
        NVOS46_PARAMETERS *p=arg;
        if(p->status==NV_OK && image_gpu_map_count<16384){
            struct image_gpu_mapping m={p->dmaOffset,p->length,p->offset,p->hClient,p->hMemory,2,0};
            image_gpu_maps[image_gpu_map_count++]=m;
            event(20,next_seq(),m.va,m.bytes,m.memory,0,0,&m,sizeof(m));
        }
    }
    if(cmd==NV_ESC_RM_ALLOC && bytes==sizeof(NVOS64_PARAMETERS)){
        NVOS64_PARAMETERS *p=arg;
        if(p->status!=NV_OK || !p->pAllocParms)return;
        if(p->hClass==0xc96f){
            const NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS *fifo=(const void *)(uintptr_t)p->pAllocParms;
            for(unsigned i=0;i<sizeof(fifo->hUserdMemory)/sizeof(fifo->hUserdMemory[0]);i++)if(fifo->hUserdMemory[i]){
                if(image_userd_count==512){event(9,next_seq(),0,0,0,-1,ENOSPC,NULL,0);break;}
                image_userds[image_userd_count++]=(typeof(image_userds[0])){p->hObjectNew,fifo->hUserdMemory[i],fifo->userdOffset[i],1};
            }
            image_protect_userds();
            return;
        }
        if(p->hClass!=0x40 && p->hClass!=0x3e && p->hClass!=0x50a0)return;
        if(image_allocation_count==8192){event(9,next_seq(),0,0,0,-1,ENOSPC,NULL,0);return;}
        struct image_allocation *a=&image_allocations[image_allocation_count++];
        a->active=1;a->control_fd=fd;a->client=p->hRoot;a->device=p->hObjectParent;
        a->memory=p->hObjectNew;a->cls=p->hClass;
        memcpy(&a->params,(void *)(uintptr_t)p->pAllocParms,sizeof(a->params));
        event(21,next_seq(),a->client,a->device,a->memory,a->cls,0,&a->params,sizeof(a->params));
    }
    if(cmd==NV_ESC_RM_FREE && bytes==sizeof(NVOS00_PARAMETERS)){
        NVOS00_PARAMETERS *p=arg;
        if(p->status==NV_OK){
            event(25,next_seq(),p->hRoot,p->hObjectOld,0,0,0,NULL,0);
            for(unsigned i=0;i<image_userd_count;i++)if(image_userds[i].channel==p->hObjectOld)image_userds[i].active=0;
            for(unsigned i=0;i<image_userd_view_count;i++)if(image_userd_views[i].active && image_userd_views[i].channel==p->hObjectOld){
                syscall(SYS_mprotect,(void *)(uintptr_t)image_userd_views[i].page,4096,PROT_READ|PROT_WRITE);image_userd_views[i].active=0;
            }
            for(unsigned i=0;i<image_gpu_map_count;i++)if(image_gpu_maps[i].client==p->hRoot && image_gpu_maps[i].memory==p->hObjectOld)image_gpu_maps[i].kind=0;
            for(unsigned j=0;j<image_import_count;j++)if(image_imports[j].client==p->hRoot && image_imports[j].memory==p->hObjectOld){
                uint64_t id=image_imports[j].view;
                for(unsigned i=0;i<8192;i++)if(maps[i].p && maps[i].id==id){
                    free(maps[i].hashes);maps[i].hashes=NULL;maps[i].p=NULL;
                    if(id<sizeof(image_host_maps)){image_host_maps[id]=0;free(image_host_previous[id]);image_host_previous[id]=NULL;free(image_host_dirty[id]);image_host_dirty[id]=NULL;}
                    event(36,next_seq(),id,0,0,0,0,NULL,0);
                }
            }
            for(unsigned i=0;i<image_allocation_count;i++)
                if(image_allocations[i].memory==p->hObjectOld && image_allocations[i].client==p->hRoot)
                    image_allocations[i].active=0;
        }
    }
}

static void image_observe_mmap(int fd,uint64_t id,void *cpu,size_t size)
{
    NvHandle memory=0;
    for(unsigned i=image_pending_count;i;i--)if(image_pending_maps[i-1].fd==fd){memory=image_pending_maps[i-1].memory;break;}
    if(!memory)return;
    event(24,next_seq(),memory,id,(uintptr_t)cpu,0,0,&size,sizeof(size));
    if(id<8193)image_map_memory[id]=memory;
    for(unsigned i=0;i<image_allocation_count;i++)if(image_allocations[i].memory==memory){
        struct image_allocation *a=&image_allocations[i];
        unsigned prot=0;
        for(unsigned j=0;j<8192;j++)if(maps[j].p && maps[j].id==id){prot=maps[j].prot;break;}
        /* CUDA also writes GPFIFO/USERD and pushbuffers through VRAM BAR maps. */
        if(id<sizeof(image_host_maps) && (prot&PROT_WRITE) &&
           (a->cls==0x40 || a->cls==0x3e || a->params.type==13)){
            image_host_maps[id]=1;image_host_previous[id]=calloc(size,1);
            image_host_begin(id,cpu,size,prot);
        }
    }
    image_protect_userds();
}

/* Preserve host command-buffer bytes before every observed doorbell, including
 * initial channel setup. Full GPU-memory checkpoints remain separate. These
 * observations retain the method stream; no QMD is decoded or regenerated. */
static void image_before_doorbell(void)
{
    if(image_auxiliary || getenv("MODELOS_IMAGE_METADATA_ONLY"))return;
    pthread_mutex_lock(&lock);
    flush_stores();
    uint64_t seq=next_seq();
    for(unsigned i=0;i<8192;i++)if(maps[i].p && maps[i].id<sizeof(image_host_maps) && image_host_maps[maps[i].id]){
        struct mapping *m=&maps[i];
        if(!(m->prot&PROT_READ))continue;
        for(size_t offset=0;offset<m->size;offset+=4096){
            unsigned char *dirty=image_host_dirty[m->id];
            if(dirty && !__atomic_load_n(dirty+offset/4096,__ATOMIC_ACQUIRE))continue;
            if(dirty){
                __atomic_store_n(dirty+offset/4096,0,__ATOMIC_RELEASE);
                if(syscall(SYS_mprotect,(char *)m->p+offset,4096,PROT_READ))_exit(126);
            }
            unsigned n=m->size-offset<4096?m->size-offset:4096;unsigned char page[4096];
            /* The RM registration pins these readable host mappings. The lock
             * also excludes the recorder's munmap/free retirement path. */
            memcpy(page,(char *)m->p+offset,n);
            unsigned char *previous=image_host_previous[m->id];
            if(!previous || !m->hashes || !m->hashes[offset/4096] || memcmp(previous+offset,page,n)){
                event(23,seq,(uintptr_t)m->p+offset,m->id,offset,0,0,page,n);
                if(previous)memcpy(previous+offset,page,n);
                if(m->hashes)m->hashes[offset/4096]=1;
            }
        }
    }
    image_flush();
    pthread_mutex_unlock(&lock);
}

static void image_map_allocations(uint64_t seq)
{
    for(unsigned at=0;at<image_allocation_count;at++){
        struct image_allocation *a=&image_allocations[at];
        if(!a->active || a->mapped || !a->params.size || a->cls==0x50a0)continue;
        a->mapped=1;
        /* A fresh registered file owns this additional CPU BAR mapping. Its GPU
         * mapping and contents remain exactly those created by the stock stack. */
        int fd=syscall(SYS_openat,AT_FDCWD,a->cls==0x3e?"/dev/nvidiactl":"/dev/nvidia0",O_RDWR|O_CLOEXEC,0);
        if(fd<0){event(22,seq,a->memory,a->params.size,0,-1,errno,NULL,0);continue;}
        if(a->cls!=0x3e){
            nv_ioctl_register_fd_t registration={.ctl_fd=a->control_fd};
            if(real_ioctl(fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_REGISTER_FD,nv_ioctl_register_fd_t),&registration)){
                event(22,seq,a->memory,a->params.size,0,-1,errno,NULL,0);close(fd);continue;
            }
        }
        nv_ioctl_nvos33_parameters_with_fd mapping={.fd=fd,.params={
            .hClient=a->client,.hDevice=a->device,.hMemory=a->memory,.length=a->params.size,
            .flags=NVOS33_FLAGS_CACHING_TYPE_DEFAULT<<23}};
        int result=real_ioctl(a->control_fd,_IOWR(NV_IOCTL_MAGIC,NV_ESC_RM_MAP_MEMORY,nv_ioctl_nvos33_parameters_with_fd),&mapping);
        if(result || mapping.params.status!=NV_OK){
            event(22,seq,a->memory,a->params.size,0,result?result:mapping.params.status,errno,NULL,0);close(fd);continue;
        }
        void *cpu=real_mmap(NULL,a->params.size,PROT_READ,MAP_SHARED,fd,0);
        if(cpu==MAP_FAILED){event(22,seq,a->memory,a->params.size,0,-1,errno,NULL,0);close(fd);continue;}
        unsigned i;for(i=0;i<8192;i++)if(!maps[i].p)break;
        if(i==8192){event(22,seq,a->memory,a->params.size,0,-1,ENOSPC,NULL,0);continue;}
        uint64_t id=++mapping_id;
        a->mirror=id;
        maps[i]=(struct mapping){.p=cpu,.size=a->params.size,.prot=PROT_READ,.id=id,
            .hashes=calloc((a->params.size+4095)/4096,sizeof(uint64_t))};
        struct {int32_t prot,flags,fd,reserved;uint64_t offset;} detail={PROT_READ,MAP_SHARED,fd,0,0};
        event(5,next_seq(),(uintptr_t)cpu,a->params.size,id,0,0,&detail,sizeof(detail));
        event(22,seq,a->memory,a->params.size,id,0,0,&cpu,sizeof(cpu));
    }
}

/* Builder-only DMA reads avoid PCIe BAR-read bandwidth for ordinary CUDA
 * allocations. Private driver/code ranges that CUDA cannot validate retain
 * the complete BAR snapshot path. No GPU program is generated or loaded. */
static void image_dma_checkpoint(uint64_t seq)
{
    /* Capture GPU-written host fences before the observer submits any CUDA
     * work. The ordinary full snapshot below is taken after its DMA copies.
     * Keep both endpoints: observer work must not qualify a production fence. */
    for(unsigned i=0;getenv("MODELOS_IMAGE_HOST_ENTRY") && i<8192;i++)if(maps[i].p && maps[i].id<8193 &&
        image_host_maps[maps[i].id] && (maps[i].prot&PROT_READ)){
        struct mapping *m=&maps[i];unsigned device=0;
        for(unsigned j=0;j<image_allocation_count;j++)if(image_allocations[j].active &&
            image_allocations[j].memory==image_map_memory[m->id]){
            struct image_allocation *a=&image_allocations[j];
            device=a->cls!=0x3e && a->params.type!=13;break;
        }
        if(device)continue;
        for(size_t offset=0;offset<m->size;offset+=4096){
            unsigned n=m->size-offset<4096?m->size-offset:4096;unsigned char page[4096];
            int status=probe_page(page,(char *)m->p+offset,n);
            if(status)event(9,seq,(uintptr_t)m->p+offset,n,m->id,-1,status,NULL,0);
            else event(43,seq,(uintptr_t)m->p+offset,m->id,offset,0,0,page,n);
        }
    }
    memset(image_dma_bytes,0,sizeof(image_dma_bytes));
    typedef int (*range_fn)(uint64_t *,size_t *,uint64_t);
    typedef int (*copy_fn)(void *,uint64_t,size_t,void *);
    typedef int (*stream_create_fn)(void **,unsigned);
    typedef int (*stream_sync_fn)(void *);
    typedef int (*host_allocate_fn)(void **,size_t);
    typedef int (*attribute_fn)(void *,int,uint64_t);
    static range_fn get_range;static copy_fn copy;static attribute_fn attribute;static unsigned char *staging;
    static stream_create_fn create_stream;static stream_sync_fn synchronize_stream;
    static host_allocate_fn allocate_host;static void *stream;
    if(!get_range){void *lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);if(!lib)return;
        get_range=dlsym(lib,"cuMemGetAddressRange_v2");copy=dlsym(lib,"cuMemcpyDtoHAsync_v2");attribute=dlsym(lib,"cuPointerGetAttribute");
        create_stream=dlsym(lib,"cuStreamCreate");synchronize_stream=dlsym(lib,"cuStreamSynchronize");allocate_host=dlsym(lib,"cuMemAllocHost_v2");}
    if(!get_range || !copy || !create_stream || !synchronize_stream || !allocate_host)return;
    if(!staging){
        /* Observer DMA must never append a tail to an engine/default stream. */
        image_auxiliary=1;event(39,next_seq(),1,0,0,0,0,NULL,0);
        pthread_mutex_unlock(&lock);inside=0;
        int status=create_stream(&stream,1); /* CU_STREAM_NON_BLOCKING */
        if(!status)status=allocate_host((void **)&staging,8*1024*1024);
        inside=1;pthread_mutex_lock(&lock);
        flush_stores();event(39,next_seq(),0,0,0,0,0,NULL,0);image_auxiliary=0;
        if(status){event(37,seq,0,0,0,status,0,NULL,0);return;}
    }
    uint64_t total=0,physical=0,allocations=0;
    for(unsigned i=0;i<image_allocation_count;i++){
        struct image_allocation *a=&image_allocations[i];
        if(!a->active || a->cls!=0x40 || !a->mirror || a->mirror>=8193)continue;
        physical+=a->params.size;allocations++;
        uint64_t address=0;
        for(unsigned j=image_gpu_map_count;j;j--){struct image_gpu_mapping *m=&image_gpu_maps[j-1];
            if(m->kind && m->client==a->client && m->memory==a->memory && !m->offset && m->bytes>=a->params.size){address=m->va;break;}}
        if(!address)continue;
        uint64_t base=0;size_t bytes=0;
        pthread_mutex_unlock(&lock);inside=0;
        int status=get_range(&base,&bytes,address);
        /* The mapping attributes also cover CUDA VMM/expandable segments. The
         * RM witness still bounds every byte to a live backing allocation. */
        if(status && attribute){
            unsigned mapped=0,type=0;
            if(!attribute(&mapped,13,address) && mapped && !attribute(&type,2,address) && type==2 &&
               !attribute(&base,19,address) && !attribute(&bytes,18,address))status=0;
        }
        inside=1;pthread_mutex_lock(&lock);
        /* Opt-in builder probe: the RM witness already supplies a live full
         * mapping of this exact allocation. Ask the existing CUDA copy API to
         * read aliases its allocation-query API does not recognize. A rejected
         * copy retains the complete BAR fallback; no bytes are omitted. */
        if(status && getenv("MODELOS_IMAGE_DMA_RM_RANGES")){base=address;bytes=a->params.size;status=0;}
        if(status || address<base || address>=base+bytes)continue;
        uint64_t readable=base+bytes-address;
        if(readable>a->params.size)readable=a->params.size;
        readable&=~4095ULL;
        struct mapping *mirror=NULL;
        for(unsigned j=0;j<8192;j++)if(maps[j].p && maps[j].id==a->mirror){mirror=&maps[j];break;}
        if(!mirror)continue;
        uint64_t offset;
        for(offset=0;offset<readable;offset+=8*1024*1024){
            size_t count=readable-offset<8*1024*1024?readable-offset:8*1024*1024;
            image_auxiliary=1;event(39,next_seq(),1,0,0,0,0,NULL,0);
            pthread_mutex_unlock(&lock);inside=0;
            uint64_t copy_start=image_time_ns();
            status=copy(staging,address+offset,count,stream);
            if(!status)status=synchronize_stream(stream);
            inside=1;pthread_mutex_lock(&lock);
            if(copy_start)image_dma_copy_ns+=image_time_ns()-copy_start;
            flush_stores();event(39,next_seq(),0,0,0,0,0,NULL,0);image_auxiliary=0;
            if(status){event(37,seq,address+offset,count,a->mirror,status,0,NULL,0);break;}
            /* A control can retain the original CUDA allocation/copy setup
             * without emitting a second checkpoint of immutable GPU state. */
            uint64_t scan_start=image_time_ns();
            if(!getenv("MODELOS_IMAGE_METADATA_ONLY"))for(size_t at=0;at<count;at+=4096){
                unsigned n=count-at<4096?count-at:4096;unsigned char *page=staging+at;
                uint64_t hash=image_hash(page,n),index=(offset+at)/4096;
                if(mirror->hashes && mirror->hashes[index]==hash)continue;
                unsigned nonzero=0;for(unsigned k=0;k<n;k++)nonzero|=page[k];
                if(nonzero)event(8,seq,(uintptr_t)mirror->p+offset+at,a->mirror,offset+at,0,0,page,n);
                else event(19,seq,(uintptr_t)mirror->p+offset+at,a->mirror,offset+at,n,0,NULL,0);
                if(mirror->hashes)mirror->hashes[index]=hash;
            }
            if(scan_start)image_dma_scan_ns+=image_time_ns()-scan_start;
            image_dma_bytes[a->mirror]=offset+count;total+=count;
        }
    }
    event(38,seq,total,physical,allocations,0,0,NULL,0);
    /* DMA may create driver staging allocations. Capture their final CPU state
     * after all auxiliary copies, before the engine's next real submission. */
    image_map_allocations(seq);
}

static void image_before_submission(uint64_t address,uint64_t id)
{
 if(image_is_userd(address,id)){
  for(unsigned i=0;i<image_userd_view_count;i++)if(image_userd_views[i].active &&
      image_userd_views[i].map==id && image_userd_views[i].put==address){image_before_doorbell();return;}
  return;
 }
 /* Contexts without a mapped USERD retain the original MMIO observation. */
 if(!image_userd_count)image_before_doorbell();
}
