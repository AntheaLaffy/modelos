// SPDX-License-Identifier: MIT
/* Reference-guest interposer only; never linked into ModelOS. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <ucontext.h>
#include <unistd.h>
#include "nvtypes.h"
#include "nvos.h"
#include "nv-ioctl.h"
#include "nv_escape.h"
#include "uvm_linux_ioctl.h"
#include "uvm-sizes.h"
#include "alloc-sizes.h"
#include "ctrl/ctrl0000/ctrl0000system.h"
#include "ctrl/ctrl0080/ctrl0080fifo.h"
#include "ctrl/ctrl2080/ctrl2080gr.h"

/* 56-byte little-endian header followed by size bytes. See decode.py. */
struct record {
    uint32_t magic, kind;
    uint64_t seq, a, b, c;
    int64_t result;
    uint32_t error, size;
};
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int sink = -1;
static uint64_t sequence, mapping_id;
static int delta_snapshots;
static __thread int inside;
static __thread volatile sig_atomic_t probing;
static __thread sigjmp_buf probe;
static struct sigaction saved_segv, saved_bus, saved_trap;
static int (*real_ioctl)(int, unsigned long, ...);
static void *(*real_mmap)(void *, size_t, int, int, int, off_t);
static void *(*real_mmap64)(void *, size_t, int, int, int, off64_t);
static int (*real_munmap)(void *, size_t);
struct mapping { void *p; size_t size; int prot; uint64_t id; uint64_t *hashes; };
static struct mapping maps[512];
static void fault(int,siginfo_t *,void *);
static void trap(int,siginfo_t *,void *);
static void install_handlers(void);
struct store {
    uint64_t seq, address, map_id, page;
    greg_t registers[NGREG];
    unsigned char instruction[16];
    unsigned completed;
};
static struct store stores[8192];
static unsigned store_count, stores_flushed;
static unsigned omit_controls[16], omit_count;
static int omitted(unsigned cmd)
{
    for(unsigned i=0;i<omit_count;i++)if(omit_controls[i]==cmd)return 1;
    return 0;
}
static __thread struct store *stepping;
static uint64_t next_seq(void) { return __atomic_add_fetch(&sequence,1,__ATOMIC_RELAXED); }

static void flush_stores(void);

static void write_all(const void *p, size_t n)
{
    while (sink >= 0 && n) {
        ssize_t got = syscall(SYS_write, sink, p, n);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) { sink = -1; break; }
        p = (const char *)p + got; n -= got;
    }
}

static void event(unsigned kind, uint64_t seq, uint64_t a, uint64_t b,
                  uint64_t c, int64_t result, unsigned error,
                  const void *data, unsigned size)
{
    struct record r = {0x31544c4d, kind, seq, a, b, c, result, error, size};
    write_all(&r, sizeof(r)); if (size) write_all(data, size);
}

static int is_nv(int fd)
{
    char path[64], name[256];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(path, name, sizeof(name)-1);
    if (n < 0) return 0;
    name[n] = 0;
    return !strncmp(name, "/dev/nvidia", 11);
}

static void buffer(unsigned kind, uint64_t seq, const void *p, size_t n,
                   unsigned role)
{
    if (!p || !n) return;
    if (n > 1024*1024) {
        event(9, seq, (uintptr_t)p, n, role, -1, E2BIG, NULL, 0); return;
    }
    char *copy = malloc(n);
    if (!copy) { event(9, seq, (uintptr_t)p,n,role,-1,ENOMEM,NULL,0); return; }
    struct iovec local = {copy,n}, remote = {(void *)p,n};
    ssize_t got = syscall(SYS_process_vm_readv,getpid(),&local,1,&remote,1,0);
    if (got == (ssize_t)n) event(kind,seq,(uintptr_t)p,n,role,0,0,copy,n);
    else event(9,seq,(uintptr_t)p,n,role,got,errno,NULL,0);
    free(copy);
}

static void control_pointees(unsigned kind,uint64_t seq,unsigned cmd,void *arg,size_t bytes)
{
    if(cmd==NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION && bytes==sizeof(NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_PARAMS)) {
        NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_PARAMS p;memcpy(&p,arg,sizeof(p));
        buffer(kind,seq,p.pDriverVersionBuffer,p.sizeOfStrings,0x1008);
        buffer(kind,seq,p.pVersionBuffer,p.sizeOfStrings,0x1010);
        buffer(kind,seq,p.pTitleBuffer,p.sizeOfStrings,0x1018);
    } else if(cmd==NV0080_CTRL_CMD_FIFO_GET_CHANNELLIST && bytes==sizeof(NV0080_CTRL_FIFO_GET_CHANNELLIST_PARAMS)) {
        NV0080_CTRL_FIFO_GET_CHANNELLIST_PARAMS p;memcpy(&p,arg,sizeof(p));
        buffer(kind,seq,p.pChannelHandleList,(size_t)p.numChannels*sizeof(NvHandle),0x1008);
        buffer(kind,seq,p.pChannelList,(size_t)p.numChannels*sizeof(NvU32),0x1010);
    } else if(cmd==NV2080_CTRL_CMD_GR_GET_INFO && bytes==sizeof(NV2080_CTRL_GR_GET_INFO_PARAMS)) {
        NV2080_CTRL_GR_GET_INFO_PARAMS p;memcpy(&p,arg,sizeof(p));
        buffer(kind,seq,p.grInfoList,(size_t)p.grInfoListSize*sizeof(NV2080_CTRL_GR_INFO),0x1008);
    } else {
        for(size_t i=0;i+8<=bytes;i+=8) {
            uint64_t p;memcpy(&p,(char *)arg+i,8);
            if(p>=0x700000000000ULL && p<0x800000000000ULL)
                event(9,seq,p,cmd,0x2000+i,-1,ENOTSUP,NULL,0);
        }
    }
}

static void nested(unsigned kind, uint64_t seq, unsigned cmd, void *arg,
                   size_t n)
{
    if (cmd == NV_ESC_RM_ALLOC && n == sizeof(NVOS64_PARAMETERS)) {
        NVOS64_PARAMETERS p; memcpy(&p,arg,sizeof(p));
        size_t bytes=p.paramsSize?p.paramsSize:alloc_size(p.hClass);
        buffer(kind,seq,(void *)(uintptr_t)p.pAllocParms,bytes,1);
        if(p.pAllocParms&&!bytes) event(9,seq,(uintptr_t)p.pAllocParms,p.hClass,1,-1,ENOTSUP,NULL,0);
        /* Rights have a separate schema; never guess a pointer's length. */
        if (p.pRightsRequested) event(9,seq,(uintptr_t)p.pRightsRequested,0,2,-1,ENOTSUP,NULL,0);
    } else if (cmd == NV_ESC_RM_ALLOC && n == sizeof(NVOS21_PARAMETERS)) {
        NVOS21_PARAMETERS p; memcpy(&p,arg,sizeof(p));
        size_t bytes=p.paramsSize?p.paramsSize:alloc_size(p.hClass);
        buffer(kind,seq,(void *)(uintptr_t)p.pAllocParms,bytes,1);
        if(p.pAllocParms&&!bytes) event(9,seq,(uintptr_t)p.pAllocParms,p.hClass,1,-1,ENOTSUP,NULL,0);
    } else if (cmd == NV_ESC_RM_CONTROL && n == sizeof(NVOS54_PARAMETERS)) {
        NVOS54_PARAMETERS p; memcpy(&p,arg,sizeof(p));
        buffer(kind,seq,(void *)(uintptr_t)p.params,p.paramsSize,3);
        control_pointees(kind,seq,p.cmd,p.params,p.paramsSize);
    }
}

__attribute__((constructor)) static void initialize(void)
{
    inside = 1;
    delta_snapshots = getenv("L1_TRACE_DELTA") && !strcmp(getenv("L1_TRACE_DELTA"),"1");
    real_ioctl = dlsym(RTLD_NEXT,"ioctl");
    real_mmap = dlsym(RTLD_NEXT,"mmap");
    real_mmap64 = dlsym(RTLD_NEXT,"mmap64");
    real_munmap = dlsym(RTLD_NEXT,"munmap");
    const char *path = getenv("L1_TRACE_DEVICE");
    const char *omit = getenv("L1_OMIT_CONTROL");
    while(omit && *omit && omit_count<16) {
        char *end;omit_controls[omit_count++]=strtoul(omit,&end,0);
        if(end==omit || *end!=',')break;
        omit=end+1;
    }
    if (path) sink = syscall(SYS_openat,AT_FDCWD,path,O_WRONLY|O_CLOEXEC,0);
    if (sink < 0) fprintf(stderr,"L1_RECORDER_NO_SINK errno=%d\n",errno);
    else event(10,next_seq(),1,0,0,0,0,"modelos-l1-v1",13);
    inside = 0;
}

int ioctl(int fd, unsigned long request, ...)
{
    va_list ap; va_start(ap,request); void *arg = va_arg(ap,void *); va_end(ap);
    if (inside || !is_nv(fd)) return real_ioctl ? real_ioctl(fd,request,arg) : syscall(SYS_ioctl,fd,request,arg);
    inside = 1;
    unsigned cmd = _IOC_NR(request); size_t n = _IOC_SIZE(request);
    char fdpath[64], name[256]; snprintf(fdpath,sizeof(fdpath),"/proc/self/fd/%d",fd);
    ssize_t namesize = readlink(fdpath,name,sizeof(name)-1);
    if (namesize < 0) namesize = 0;
    name[namesize] = 0;
    if (strstr(name,"nvidia-uvm")) n = uvm_size(request);
    pthread_mutex_lock(&lock);
    flush_stores();
    uint64_t seq = next_seq();
    event(1,seq,fd,request,(uintptr_t)arg,0,0,name,namesize);
    buffer(11,seq,arg,n,0);
    void *payload = arg; size_t payload_size = n;
    if (cmd == NV_ESC_IOCTL_XFER_CMD && n == sizeof(nv_ioctl_xfer_t)) {
        nv_ioctl_xfer_t x; memcpy(&x,arg,sizeof(x));
        cmd=x.cmd; payload=(void *)(uintptr_t)x.ptr; payload_size=x.size;
        buffer(11,seq,payload,payload_size,4);
    }
    nested(11,seq,cmd,payload,payload_size);
    if (!n) event(9,seq,fd,request,0,-1,ENOTSUP,NULL,0);
    pthread_mutex_unlock(&lock);
    int result,error;
    if(cmd==NV_ESC_RM_CONTROL && payload_size==sizeof(NVOS54_PARAMETERS) &&
       omitted(((NVOS54_PARAMETERS *)payload)->cmd)) {
        ((NVOS54_PARAMETERS *)payload)->status=NV_ERR_NOT_SUPPORTED;
        pthread_mutex_lock(&lock);
        event(17,seq,((NVOS54_PARAMETERS *)payload)->cmd,0,0,0,0,NULL,0);
        pthread_mutex_unlock(&lock);
        result=0;error=0;
    } else { result=real_ioctl(fd,request,arg);error=errno; }
    pthread_mutex_lock(&lock);
    flush_stores();
    buffer(12,seq,arg,n,0);
    if (payload != arg) buffer(12,seq,payload,payload_size,4);
    nested(12,seq,cmd,payload,payload_size);
    event(2,seq,fd,request,(uintptr_t)arg,result,error,NULL,0);
    pthread_mutex_unlock(&lock);
    inside=0; errno=error; return result;
}

static void mapped(void *p,size_t n,int prot,int flags,int fd,uint64_t off)
{
    if (!is_nv(fd)) return;
    pthread_mutex_lock(&lock);
    uint64_t id = ++mapping_id;
    struct { int32_t prot,flags,fd,reserved; uint64_t offset; } detail={prot,flags,fd,0,off};
    event(5,next_seq(),(uintptr_t)p,n,id,p==MAP_FAILED?-1:0,errno,&detail,sizeof(detail));
    if (p!=MAP_FAILED) {
        unsigned i;
        for(i=0;i<512;i++) if(!maps[i].p) { maps[i]=(struct mapping){.p=p,.size=n,.prot=prot,.id=id}; if(delta_snapshots)maps[i].hashes=calloc((n+4095)/4096,sizeof(uint64_t)); break; }
        if(i==512) event(9,sequence,(uintptr_t)p,n,id,-1,ENOSPC,NULL,0);
        if(prot==PROT_WRITE) {
            install_handlers();
            if(syscall(SYS_mprotect,p,n,PROT_READ))
                event(9,next_seq(),(uintptr_t)p,n,id,-1,errno,NULL,0);
        }
    }
    pthread_mutex_unlock(&lock);
}

void *mmap(void *a,size_t n,int prot,int flags,int fd,off_t off)
{
    void *p=real_mmap?real_mmap(a,n,prot,flags,fd,off):(void *)syscall(SYS_mmap,a,n,prot,flags,fd,off);
    if(!inside){inside=1;mapped(p,n,prot,flags,fd,off);inside=0;} return p;
}
void *mmap64(void *a,size_t n,int prot,int flags,int fd,off64_t off)
{
    void *p=real_mmap64?real_mmap64(a,n,prot,flags,fd,off):(void *)syscall(SYS_mmap,a,n,prot,flags,fd,off);
    if(!inside){inside=1;mapped(p,n,prot,flags,fd,off);inside=0;} return p;
}
int munmap(void *p,size_t n)
{
    if(!inside) {
        inside=1;pthread_mutex_lock(&lock);
        for(unsigned i=0;i<512;i++) if(maps[i].p==p) {
            event(6,next_seq(),(uintptr_t)p,n,maps[i].id,0,0,NULL,0);free(maps[i].hashes);maps[i].hashes=NULL;maps[i].p=NULL;
        }
        pthread_mutex_unlock(&lock);inside=0;
    }
    return real_munmap?real_munmap(p,n):syscall(SYS_munmap,p,n);
}

static void fault(int sig,siginfo_t *info,void *context)
{
    if(probing) siglongjmp(probe,sig);
    ucontext_t *uc=context;
    if(sig==SIGSEGV && (uc->uc_mcontext.gregs[REG_ERR]&2)) {
        uintptr_t address=(uintptr_t)info->si_addr;
        for(unsigned i=0;i<512;i++) if(maps[i].p && maps[i].prot==PROT_WRITE &&
            address>=(uintptr_t)maps[i].p && address-(uintptr_t)maps[i].p<maps[i].size) {
            unsigned slot=__atomic_fetch_add(&store_count,1,__ATOMIC_RELAXED);
            if(slot>=8192) _exit(121);
            struct store *s=&stores[slot];
            s->seq=next_seq();s->address=address;s->map_id=maps[i].id;s->page=address&~4095ULL;
            for(unsigned j=0;j<NGREG;j++)s->registers[j]=uc->uc_mcontext.gregs[j];
            const unsigned char *pc=(void *)uc->uc_mcontext.gregs[REG_RIP];
            for(unsigned j=0;j<16;j++)s->instruction[j]=pc[j];
            stepping=s;
            if(syscall(SYS_mprotect,(void *)s->page,4096,PROT_READ|PROT_WRITE))_exit(122);
            uc->uc_mcontext.gregs[REG_EFL]|=0x100;return;
        }
    }
    struct sigaction *old=sig==SIGBUS?&saved_bus:&saved_segv;
    if(old->sa_handler==SIG_IGN) return;
    if(old->sa_handler==SIG_DFL) { sigaction(sig,old,NULL);raise(sig);return; }
    if(old->sa_flags&SA_SIGINFO) old->sa_sigaction(sig,info,context);
    else old->sa_handler(sig);
}

static void trap(int sig,siginfo_t *info,void *context)
{
    if(stepping) {
        ucontext_t *uc=context;
        uc->uc_mcontext.gregs[REG_EFL]&=~0x100;
        if(syscall(SYS_mprotect,(void *)stepping->page,4096,PROT_READ))_exit(123);
        __atomic_store_n(&stepping->completed,1,__ATOMIC_RELEASE);stepping=NULL;return;
    }
    if(saved_trap.sa_handler==SIG_IGN)return;
    if(saved_trap.sa_handler==SIG_DFL){sigaction(sig,&saved_trap,NULL);raise(sig);return;}
    if(saved_trap.sa_flags&SA_SIGINFO)saved_trap.sa_sigaction(sig,info,context);
    else saved_trap.sa_handler(sig);
}

static void install_handlers(void)
{
    struct sigaction action={.sa_sigaction=fault,.sa_flags=SA_SIGINFO},current;
    sigemptyset(&action.sa_mask);
    sigaction(SIGSEGV,NULL,&current);
    if(current.sa_sigaction!=fault)sigaction(SIGSEGV,&action,&saved_segv);
    sigaction(SIGBUS,NULL,&current);
    if(current.sa_sigaction!=fault)sigaction(SIGBUS,&action,&saved_bus);
    action.sa_sigaction=trap;sigaction(SIGTRAP,NULL,&current);
    if(current.sa_sigaction!=trap)sigaction(SIGTRAP,&action,&saved_trap);
}

static void flush_stores(void)
{
    unsigned count=__atomic_load_n(&store_count,__ATOMIC_RELAXED);
    while(stores_flushed<count && stores_flushed<8192) {
        struct store *s=&stores[stores_flushed];
        if(!__atomic_load_n(&s->completed,__ATOMIC_ACQUIRE))break;
        event(14,s->seq,s->address,s->map_id,s->page,0,0,s,sizeof(*s));
        stores_flushed++;
    }
}

static int probe_page(void *out,const void *source,unsigned bytes)
{
    int sig=sigsetjmp(probe,1);
    if(!sig) { probing=1;memcpy(out,source,bytes); }
    probing=0;
    return sig;
}

/* Snapshots are observations, NOT an instruction-level CPU write trace. */
void l1_checkpoint(const char *label)
{
    inside=1;pthread_mutex_lock(&lock);
    flush_stores();
    uint64_t seq=next_seq();
    event(7,seq,0,0,0,0,0,label,strlen(label));
    if(!strcmp(label,"released")) {
        pthread_mutex_unlock(&lock);inside=0;return;
    }
    install_handlers();
    for(unsigned i=0;i<512;i++) if(maps[i].p) {
        struct mapping *m=&maps[i];
        if(m->prot==PROT_WRITE) continue; /* Store traps, never MMIO reads. */
        if(!(m->prot&PROT_READ) || m->size>64*1024*1024) {
            event(9,seq,(uintptr_t)m->p,m->size,m->id,-1,E2BIG,NULL,0);continue;
        }
        unsigned changed=0;
        for(size_t offset=0;offset<m->size;offset+=4096) {
            unsigned n=m->size-offset<4096?m->size-offset:4096;
            unsigned char page[4096];
            int sig=probe_page(page,(char *)m->p+offset,n);
            if(!sig) {
                uint64_t hash=1469598103934665603ULL;
                if(m->hashes)for(unsigned j=0;j<n;j++)hash=(hash^page[j])*1099511628211ULL;
                if(!m->hashes||m->hashes[offset/4096]!=hash) {
                    event(8,seq,(uintptr_t)m->p+offset,m->id,offset,0,0,page,n);changed++;
                    if(m->hashes)m->hashes[offset/4096]=hash;
                }
            } else { probing=0;event(9,seq,(uintptr_t)m->p+offset,n,m->id,-1,sig,NULL,0); }
        }
        if(delta_snapshots)event(18,seq,m->id,(m->size+4095)/4096,changed,0,0,NULL,0);
    }
    pthread_mutex_unlock(&lock);inside=0;
}

__attribute__((destructor)) static void finalize(void)
{
    inside=1;pthread_mutex_lock(&lock);flush_stores();
    event(16,next_seq(),store_count,stores_flushed,0,0,0,NULL,0);
    pthread_mutex_unlock(&lock);
}
