/* SPDX-License-Identifier: MIT
 * Appended to the existing production recorder, not a replacement GPU tracer.
 * Large explicit CUDA host buffers use a source write journal and page hashes.
 * Closed-driver private pages use CPU write faults at submission fences. Full checkpoints
 * validate journal coverage; an unjournaled change fails capture, never silently
 * omits state. No arithmetic or GPU instruction is introduced here.
 */
#include <sys/stat.h>
#define MOS_BANK_MIN (32ULL << 20)
#define MOS_MUTABLE_LIMIT (256ULL << 20)
struct mos_host_segment {
    uintptr_t address;
    size_t bytes, pages, pending;
    uint64_t *hash,*cpu_hash;
    uint32_t *queue;
    unsigned char *dirty, *known, *gpu_output,*device_roles;
    uint32_t *file;
    uint64_t *file_offset;
    uint16_t *owned;
    uint32_t *private_pages;
    uint32_t *private_slot;
    unsigned char *private_previous,*private_valid,*write_watch,*write_dirty;
    size_t private_shadow_bytes;
    size_t owned_pages, private_count, watch_pages;
    uint64_t flush_ns, flush_calls, fence_pages;
    uint64_t pending_scope;
    int bank,uvm_pool,watch_policy;
};
static struct mos_host_segment mos_segments[8193];
static size_t mos_small_segments[8193];
static __thread size_t mos_host_scope_bytes;
static __thread uintptr_t mos_host_scope_address;
static __thread uint64_t mos_host_scope_epoch;
static uint64_t mos_host_next_epoch;
static uint64_t mos_segment_shadow_bytes, mos_segment_bank_bytes;
static uint64_t mos_segment_shadow_peak;
static uint64_t mos_private_shadow_bytes;
static uint64_t mos_segment_journal_pages, mos_segment_checkpoint_pages;
static uint64_t mos_private_faults,mos_private_fence_pages;
static uint64_t mos_segment_reference_pages, mos_segment_reference_bytes, mos_segment_payload_bytes;
static struct { char path[1024]; uint64_t bytes; } mos_files[128];
static unsigned mos_file_count;
static void mos_gpu_upload(void *,const void *,size_t,int);
static void mos_cpu_origin(uintptr_t,size_t,unsigned,uint64_t);
static void mos_file_source(int,void *,size_t,uint64_t);
static void mos_host_claim(void *,size_t,uint64_t,int);
static void mos_host_release(void *);
static int mos_host_destination(const void *,size_t);
void modelos_strata_publish_cpu(void);
struct mos_transfer;
static struct mos_transfer *mos_transfer_begin(const void *,size_t,int);
static void mos_transfer_end(struct mos_transfer *);

static int mos_model_path(const char *path)
{
    size_t n=strlen(path);
    return !strncmp(path,"/model/",7) ||
        (!strncmp(path,"/var/tmp/modelos-disk-tier/pack-",sizeof("/var/tmp/modelos-disk-tier/pack-")-1) && n>=4 && !strcmp(path+n-4,".raw"));
}

static int mos_segment_attach(uint64_t id, uintptr_t address, size_t bytes)
{
    int explicit_host = mos_host_scope_bytes &&
        ((!mos_host_scope_address && bytes<=mos_host_scope_bytes+8192) ||
         (mos_host_scope_address && address<mos_host_scope_address+mos_host_scope_bytes &&
          mos_host_scope_address<address+bytes));
    /* Staging rings allocate many separate ~3 MiB registered buffers. They
     * also need journals: aggregate full shadows/scans would recreate the
     * original problem even though each buffer is below the bank threshold. */
    if (bytes < MOS_BANK_MIN && !(explicit_host && bytes >= (1ULL<<20))) {
        if (mos_segment_shadow_bytes + mos_private_shadow_bytes + bytes > MOS_MUTABLE_LIMIT) {
            event(9,next_seq(),address,bytes,id,-1,E2BIG,NULL,0);
            _exit(201);
        }
        mos_segment_shadow_bytes += bytes;
        if (id>=8193) _exit(202);
        mos_small_segments[id]=bytes;
        if(mos_segment_shadow_bytes+mos_private_shadow_bytes>mos_segment_shadow_peak)
            mos_segment_shadow_peak=mos_segment_shadow_bytes+mos_private_shadow_bytes;
        return 0;
    }
    if (id >= 8193) _exit(202);
    struct mos_host_segment *s = &mos_segments[id];
    s->address=address;s->bytes=bytes;s->pages=(bytes+4095)/4096;
    s->hash=calloc(s->pages,sizeof(*s->hash));
    s->cpu_hash=calloc(s->pages,sizeof(*s->cpu_hash));s->device_roles=calloc(s->pages,1);
    s->queue=calloc(s->pages,sizeof(*s->queue));
    s->dirty=calloc(s->pages,1);s->known=calloc(s->pages,1);
    s->gpu_output=calloc(s->pages,1);
    s->file=calloc(s->pages,sizeof(*s->file));
    s->file_offset=calloc(s->pages,sizeof(*s->file_offset));
    s->owned=calloc(s->pages,sizeof(*s->owned));
    s->private_pages=calloc(s->pages,sizeof(*s->private_pages));
    s->private_slot=calloc(s->pages,sizeof(*s->private_slot));
    s->write_watch=calloc(s->pages,1);s->write_dirty=calloc(s->pages,1);
    if (!s->cpu_hash||!s->device_roles||!s->hash||!s->queue||!s->dirty||!s->known||!s->gpu_output||!s->file||!s->file_offset||!s->owned||!s->private_pages||!s->private_slot||!s->write_watch||!s->write_dirty) _exit(203);
    s->pending_scope=explicit_host?mos_host_scope_epoch:0;
    /* A CUDA host allocation can initialize unrelated driver semaphore pools.
     * Only the actual returned range, not its surrounding call, is owned. */
    if(bytes<=MOS_MUTABLE_LIMIT){for(size_t p=0;p<s->pages;p++)s->private_pages[s->private_count++]=(uint32_t)p;}
    /* Unknown large imports may be private driver state. Bound their scan;
     * Strata's bank annotations must exist before a larger range is used. */
    if (!s->pending_scope && bytes>MOS_MUTABLE_LIMIT) {
        event(9,next_seq(),address,bytes,id,-1,ENOTSUP,NULL,0);
        _exit(204);
    }
    if(!s->pending_scope && s->private_count){
        s->private_shadow_bytes=s->private_count*4096;
        if(mos_segment_shadow_bytes+mos_private_shadow_bytes+s->private_shadow_bytes>MOS_MUTABLE_LIMIT)_exit(204);
        s->private_previous=malloc(s->private_shadow_bytes);
        s->private_valid=calloc(s->private_count,1);
        if(!s->private_previous || !s->private_valid)_exit(203);
        for(size_t p=0;p<s->private_count;p++)s->private_slot[s->private_pages[p]]=(uint32_t)p+1;
        mos_private_shadow_bytes+=s->private_shadow_bytes;
        uint64_t total=mos_segment_shadow_bytes+mos_private_shadow_bytes;
        if(total>mos_segment_shadow_peak)mos_segment_shadow_peak=total;
    }
    return 1;
}

/* Semaphore-pool VMAs disable both halves if split (uvm_vm_open_semaphore_pool).
 * Anonymous and ordinary RM pages may be protected individually. UVM VMAs
 * require a whole-VMA store trap; only an explicit semaphore pool is eligible. */
static int mos_private_policy(struct mos_host_segment *s)
{
    if(s->watch_policy)return s->watch_policy;
    FILE *file=fopen("/proc/self/maps","r");if(!file)return 3;
    char line[2048],permissions[5];int policy=3;
    while(fgets(line,sizeof(line),file)){
        unsigned long long lo,hi;
        if(sscanf(line,"%llx-%llx %4s",&lo,&hi,permissions)!=3)continue;
        if(s->address<lo || s->address>=hi)continue;
        unsigned id=(unsigned)(s-mos_segments);
        if(permissions[0]=='r' && (permissions[1]=='w' || image_is_userd(s->address,id))){
            if(strstr(line,"/dev/nvidia-uvm"))policy=s->uvm_pool && s->address==lo && s->bytes==hi-lo?2:3;
            else policy=1;
        }
        fprintf(stderr,"STRATA_CAPTURE_POLICY bank=%u pool=%d policy=%d vma=%s",id,s->uvm_pool,policy,line);
        break;
    }
    fclose(file);s->watch_policy=policy;return policy;
}
static void mos_private_disarm(struct mos_host_segment *s)
{
    if(s->watch_policy==2 && s->watch_pages){
        syscall(SYS_mprotect,(void *)s->address,s->bytes,PROT_READ|PROT_WRITE);
        memset(s->write_watch,0,s->pages);memset(s->write_dirty,0,s->pages);s->watch_pages=0;
        return;
    }
    for(size_t page=0;page<s->pages;page++)if(s->write_watch[page]){
        syscall(SYS_mprotect,(void *)(s->address+page*4096),4096,PROT_READ|PROT_WRITE);
        s->write_watch[page]=0;s->write_dirty[page]=0;s->watch_pages--;
    }
}
static __thread struct mos_host_segment *mos_private_stepping;
/* Accepted stores have one contiguous destination of at most 64 bytes.
 * TF interrupts REP string operations after each iteration. Unknown/XSAVE/
 * scatter instructions reject the capture rather than guessing a write set. */
static int mos_private_store(const unsigned char *code)
{
    unsigned at=0;
    while(at<8 && (code[at]==0x66 || code[at]==0x67 || code[at]==0xf0 ||
          code[at]==0xf2 || code[at]==0xf3 || (code[at]>=0x40 && code[at]<=0x4f)))at++;
    unsigned op=code[at++];
    if(op==0xc5){at++;op=code[at++];return op==0x11 || op==0x13 || op==0x17 || op==0x29 || op==0x7e || op==0x7f || op==0xd6 || op==0xe7;}
    if(op==0xc4){if((code[at]&31)!=1)return 0;at+=2;op=code[at++];return op==0x11 || op==0x13 || op==0x17 || op==0x29 || op==0x7e || op==0x7f || op==0xd6 || op==0xe7;}
    if(op==0x0f){op=code[at];return op==0x11 || op==0x13 || op==0x17 || op==0x29 || op==0x7e || op==0x7f || op==0xb0 || op==0xb1 || op==0xc0 || op==0xc1 || op==0xd6 || op==0xe7;}
    return op==0x88 || op==0x89 || op==0xc6 || op==0xc7 || op==0x86 || op==0x87 ||
        op==0xa4 || op==0xa5 || op==0xaa || op==0xab ||
        op==0x80 || op==0x81 || op==0x83 || op==0xc0 || op==0xc1 || op==0xd0 || op==0xd1 ||
        ((op==0xfe || op==0xff) && ((code[at]>>3)&7)<2) ||
        (op<=0x31 && (op&7)<=1);
}
/* CPU writes and GPU DMA state are distinct observations. GPU writes cannot
 * trigger this handler; complete checkpoints still read all private pages. */
static int mos_private_fault(uintptr_t address)
{
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(address<s->address || address-s->address>=s->bytes)continue;
        size_t page=(address-s->address)/4096;
        if(!__atomic_load_n(&s->write_watch[page],__ATOMIC_ACQUIRE) || image_is_userd(address,id))continue;
        __atomic_store_n(&s->write_dirty[page],1,__ATOMIC_RELEASE);
        __atomic_fetch_add(&mos_private_faults,1,__ATOMIC_RELAXED);
        if(s->watch_policy==2){
            /* The context is supplied by the existing SIGSEGV hook below. */
            return 2;
        }
        if(syscall(SYS_mprotect,(void *)(s->address+page*4096),4096,PROT_READ|PROT_WRITE))_exit(215);
        return 1;
    }
    return 0;
}
static void mos_private_step(uintptr_t address,void *context)
{
    ucontext_t *uc=context;
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(s->watch_policy!=2 || address<s->address || address-s->address>=s->bytes)continue;
        const unsigned char *code=(void *)uc->uc_mcontext.gregs[REG_RIP];
        if(mos_private_stepping || stepping || !mos_private_store(code)){
            fprintf(stderr,"STRATA_CAPTURE_STORE_UNSUPPORTED rip=%llx bytes=%02x%02x%02x%02x\n",
                (unsigned long long)uc->uc_mcontext.gregs[REG_RIP],code[0],code[1],code[2],code[3]);_exit(216);
        }
        size_t page=(address-s->address)/4096;
        if(page+1<s->pages)__atomic_store_n(&s->write_dirty[page+1],1,__ATOMIC_RELEASE);
        mos_private_stepping=s;
        if(syscall(SYS_mprotect,(void *)s->address,s->bytes,PROT_READ|PROT_WRITE))_exit(215);
        uc->uc_mcontext.gregs[REG_EFL]|=0x100;return;
    }
    _exit(216);
}
static int mos_private_trap(void *context)
{
    struct mos_host_segment *s=mos_private_stepping;if(!s)return 0;
    ucontext_t *uc=context;uc->uc_mcontext.gregs[REG_EFL]&=~0x100;
    if(syscall(SYS_mprotect,(void *)s->address,s->bytes,PROT_READ))_exit(215);
    mos_private_stepping=NULL;return 1;
}
static int mos_private_arm(struct mos_host_segment *s,size_t page,uint64_t id)
{
    uintptr_t address=s->address+page*4096;
    if(mos_private_policy(s)!=1 || address%4096 || page*4096+4096>s->bytes || image_is_userd(address,id))return 0;
    install_handlers();
    if(!s->write_watch[page])s->watch_pages++;
    __atomic_store_n(&s->write_watch[page],1,__ATOMIC_RELEASE);
    if(syscall(SYS_mprotect,(void *)address,4096,PROT_READ))_exit(215);
    return 1;
}
static void mos_private_arm_pool(struct mos_host_segment *s)
{
    if(s->watch_pages || s->owned_pages || s->pending_scope || mos_private_policy(s)!=2)return;
    install_handlers();
    for(size_t page=0;page<s->pages;page++)__atomic_store_n(&s->write_watch[page],1,__ATOMIC_RELEASE);
    s->watch_pages=s->pages;
    if(syscall(SYS_mprotect,(void *)s->address,s->bytes,PROT_READ))_exit(215);
}
static void mos_uvm_pool(uint64_t id)
{
    if(!id || id>=8193)return;
    /* This explicit UVM object is private even when first CUDA context
     * initialization happens inside the application's first cudaHostAlloc. */
    mos_segments[id].uvm_pool=1;mos_segments[id].pending_scope=0;
}

static void mos_segment_retire(uint64_t id)
{
    if (id>=8193) return;
    struct mos_host_segment *s=&mos_segments[id];
    mos_segment_shadow_bytes-=mos_small_segments[id];mos_small_segments[id]=0;
    mos_segment_bank_bytes-=s->owned_pages*4096;
    mos_private_disarm(s);
    free(s->write_watch);free(s->write_dirty);
    free(s->cpu_hash);free(s->device_roles);
    free(s->hash);free(s->queue);free(s->dirty);free(s->known);free(s->gpu_output);
    free(s->file);free(s->file_offset);
    free(s->owned);free(s->private_pages);
    mos_private_shadow_bytes-=s->private_shadow_bytes;
    free(s->private_slot);free(s->private_previous);free(s->private_valid);
    memset(s,0,sizeof(*s));
}

static void mos_segment_mark(void *pointer,size_t bytes,int gpu)
{
    uintptr_t address=(uintptr_t)pointer;
    if (!bytes || address+bytes<address) return;
    int previous=inside;inside=1;
    pthread_mutex_lock(&lock);
    for (unsigned id=1;id<8193;id++) {
        struct mos_host_segment *s=&mos_segments[id];
        if (!s->bytes || address>=s->address+s->bytes || s->address>=address+bytes) continue;
        size_t first=(address>s->address?address-s->address:0)/4096;
        size_t end=address+bytes<s->address+s->bytes?address+bytes-s->address:s->bytes;
        size_t last=(end+4095)/4096;
        for (size_t page=first;page<last;page++) {
            s->gpu_output[page]=gpu!=0;
            s->file[page]=0;
            if (!s->dirty[page]) {s->dirty[page]=1;s->queue[s->pending++]=(uint32_t)page;}
        }
    }
    pthread_mutex_unlock(&lock);inside=previous;
}

void modelos_strata_host_written(void *pointer,size_t bytes)
{ mos_segment_mark(pointer,bytes,0); }

/* Only read-only model mappings qualify. Mutable/COW mappings and unknown
 * pointers retain normal data records. Query the current VMA instead of
 * caching address provenance across unmap/reuse. The model disk is mounted
 * read-only throughout capture; callers retain their source mapping at this
 * production memcpy boundary. No file contents are duplicated in the trace. */
void modelos_strata_host_copied(void *destination,const void *source,size_t bytes)
{
    mos_segment_mark(destination,bytes,0);
    if(bytes<4096 || inside)return;
    uintptr_t dst=(uintptr_t)destination,src=(uintptr_t)source;
    if(bytes>UINTPTR_MAX-dst || bytes>UINTPTR_MAX-src)return;
    int previous=inside;inside=1;
    pthread_mutex_lock(&lock);
    int relevant=0;
    for(unsigned id=1;id<8193;id++) {
        struct mos_host_segment *s=&mos_segments[id];
        if(s->bank && dst<s->address+s->bytes && s->address<dst+bytes){relevant=1;break;}
    }
    pthread_mutex_unlock(&lock);
    /* Startup packers also use ordinary heap staging before CUDA registration.
     * Keep only provenance for large immutable copies, never a byte shadow. */
    if(!relevant && bytes<(64ULL<<10)){inside=previous;return;}
    FILE *maps_file=fopen("/proc/self/maps","r");
    char line[2048],path[1024]={0},permissions[5];
    uint64_t file_offset=0;
    if(maps_file) {
        while(fgets(line,sizeof(line),maps_file)) {
            unsigned long long lo,hi,offset;
            int consumed=0;
            if(sscanf(line,"%llx-%llx %4s %llx %*s %*s %n",&lo,&hi,permissions,&offset,&consumed)!=4)continue;
            if(src<lo || src>=hi || bytes>hi-src || permissions[0]!='r' || permissions[1]=='w')continue;
            char *name=line+consumed;
            name[strcspn(name,"\n")]=0;
            if(!mos_model_path(name))break;
            if(strlen(name)>=sizeof(path))break;
            strcpy(path,name);file_offset=offset+src-lo;break;
        }
        fclose(maps_file);
    }
    if(!path[0]){inside=previous;return;}
    struct stat st;
    if(stat(path,&st) || st.st_size<0 || file_offset>(uint64_t)st.st_size ||
       bytes>(uint64_t)st.st_size-file_offset){inside=previous;return;}
    pthread_mutex_lock(&lock);
    unsigned file=0;
    for(unsigned i=0;i<mos_file_count;i++)
        if(!strcmp(path,mos_files[i].path) && (uint64_t)st.st_size==mos_files[i].bytes){file=i+1;break;}
    if(!file) {
        if(mos_file_count>=128)_exit(211);
        unsigned i=mos_file_count++;
        strcpy(mos_files[i].path,path);mos_files[i].bytes=(uint64_t)st.st_size;file=i+1;
        event(46,next_seq(),file,(uint64_t)st.st_size,0,0,0,path,strlen(path));
    }
    mos_cpu_origin(dst,bytes,file,file_offset);
    for(unsigned id=1;id<8193;id++) {
        struct mos_host_segment *s=&mos_segments[id];
        if(!s->bank || dst>=s->address+s->bytes || s->address>=dst+bytes)continue;
        size_t first=dst>s->address?(dst-s->address+4095)/4096:0;
        size_t last=(dst+bytes<s->address+s->bytes?dst+bytes-s->address:s->bytes)/4096;
        for(size_t page=first;page<last;page++) {
            s->file[page]=file;
            s->file_offset[page]=file_offset+s->address+page*4096-dst;
        }
    }
    pthread_mutex_unlock(&lock);inside=previous;
}

/* DirectFile and the pack loader already read into the engine's buffers. The
 * libc return is the publication point, including writes performed by read(2)
 * rather than by an instrumented host memcpy. */
ssize_t pread(int fd,void *dst,size_t bytes,off_t offset)
{
    typedef ssize_t (*fn)(int,void *,size_t,off_t);
    fn real=(fn)dlsym(RTLD_NEXT,"pread");
    if(!real){errno=ENOSYS;return -1;}
    ssize_t ret=real(fd,dst,bytes,offset);
    if(ret>0&&!inside){mos_segment_mark(dst,(size_t)ret,0);if(offset>=0)mos_file_source(fd,dst,(size_t)ret,(uint64_t)offset);}
    return ret;
}

size_t fread(void *dst,size_t bytes,size_t count,FILE *file)
{
    typedef size_t (*fn)(void *,size_t,size_t,FILE *);
    fn real=(fn)dlsym(RTLD_NEXT,"fread");
    if(!real){errno=ENOSYS;return 0;}
    if(inside)return real(dst,bytes,count,file);
    MOS_TIMER(5);
    /* GGUF metadata uses hundreds of thousands of tiny stdio reads. Neither
     * their file position nor unregistered parser heap is capture state. */
    if(!bytes || count<=4095/bytes){
        size_t ret=real(dst,bytes,count,file);
        if(ret && mos_host_destination(dst,bytes*ret))mos_segment_mark(dst,bytes*ret,0);
        return ret;
    }
    flockfile(file);off_t offset=ftello(file);
    size_t ret=real(dst,bytes,count,file);
    if(ret){mos_segment_mark(dst,bytes*ret,0);if(offset>=0)mos_file_source(fileno(file),dst,bytes*ret,(uint64_t)offset);}
    funlockfile(file);
    return ret;
}

static void mos_segment_page(uint64_t id,size_t page,uint64_t seq,int full)
{
    struct mos_host_segment *s=&mos_segments[id];
    size_t offset=page*4096;
    unsigned n=s->bytes-offset<4096?s->bytes-offset:4096;
    unsigned slot=s->private_slot[page];
    unsigned char *previous=slot && s->private_previous?s->private_previous+(size_t)(slot-1)*4096:NULL;
    /* Like the production recorder's bounded private shadow, compare pinned
     * driver pages directly. Application banks never have this byte shadow.
     * The recorder lock excludes their munmap/retirement path. */
    if(previous && s->private_valid[slot-1] && s->known[page] &&
       !memcmp(previous,(void *)(s->address+offset),n))return;
    unsigned char data[4096];
    int signal=probe_page(data,(void *)(s->address+offset),n);
    if (signal) {
        probing=0;
        fprintf(stderr,"STRATA_CAPTURE_READ_FAULT bank=%llu address=%llx offset=%zu bytes=%u signal=%d full=%d watched=%u dirty=%u owned=%u pending_scope=%llu\n",
            (unsigned long long)id,(unsigned long long)s->address,offset,n,signal,full,
            s->write_watch[page],s->write_dirty[page],s->owned[page],(unsigned long long)s->pending_scope);
        mos_capture_stats();event(9,seq,s->address+offset,n,id,-1,signal,NULL,0);image_flush();_exit(205);
    }
    uint64_t hash=image_hash(data,n);
    uint64_t cpu_hash=mos_role_cpu_hash(id,page,data,n,hash);
    if (s->known[page] && s->hash[page]==hash) {
        s->cpu_hash[page]=cpu_hash;
        if(previous){memcpy(previous,data,n);s->private_valid[slot-1]=1;}
        return;
    }
    if (full && s->known[page] && s->cpu_hash[page]!=cpu_hash && !s->dirty[page] && !s->gpu_output[page] && s->owned[page]) {
        event(9,seq,s->address+offset,n,id,-1,ENODATA,NULL,0);
        fprintf(stderr,"STRATA_CAPTURE_UNJOURNALED bank=%llu address=%llx offset=%zu bytes=%u file=%u old=%llx new=%llx\n",
            (unsigned long long)id,(unsigned long long)s->address,offset,n,s->file[page],
            (unsigned long long)s->hash[page],(unsigned long long)hash);
        image_flush();
        _exit(206); /* A source write annotation is missing. */
    }
    if(s->file[page]) {
        uint64_t reference[2]={s->file_offset[page],hash};
        event(47,seq,s->address+offset,id,offset,s->file[page],0,reference,sizeof(reference));
        mos_segment_reference_pages++;mos_segment_reference_bytes+=n;
    } else if (full) {
        unsigned nonzero=0;for(unsigned i=0;i<n;i++)nonzero|=data[i];
        if (nonzero) {event(8,seq,s->address+offset,id,offset,0,0,data,n);mos_segment_payload_bytes+=n;}
        else event(19,seq,s->address+offset,id,offset,n,0,NULL,0);
    } else {event(23,seq,s->address+offset,id,offset,0,0,data,n);mos_segment_payload_bytes+=n;}
    s->known[page]=1;s->hash[page]=hash;s->cpu_hash[page]=cpu_hash;
    if(previous){memcpy(previous,data,n);s->private_valid[slot-1]=1;}
}

static int mos_segment_flush(uint64_t id,uint64_t seq,int full)
{
    MOS_TIMER(2);
    if (id>=8193 || !mos_segments[id].bytes) return 0;
    struct mos_host_segment *s=&mos_segments[id];
    if (full) {
        for (size_t page=0;page<s->pages;page++) {
            mos_segment_page(id,page,seq,full);
            mos_segment_checkpoint_pages++;
        }
    } else {
        for(size_t i=0;i<s->private_count;i++){
            size_t page=s->private_pages[i];
            /* USERD CPU stores already have the original instruction-level
             * records. After its first snapshot, do not read back GPU-updated
             * GET/semaphore state as another CPU submission observation. The
             * full checkpoint still reads it. */
            if(s->known[page] && image_is_userd(s->address+page*4096,id))continue;
            if(!s->pending_scope && s->write_watch[page]){
                if(!__atomic_exchange_n(&s->write_dirty[page],0,__ATOMIC_ACQ_REL))continue;
                mos_private_arm(s,page,id);
            }
            mos_segment_page(id,page,seq,0);mos_private_fence_pages++;s->fence_pages++;
            if(!s->pending_scope && !s->write_watch[page])mos_private_arm(s,page,id);
        }
        for (size_t i=0;i<s->pending;i++) {
            mos_segment_page(id,s->queue[i],seq,0);
            mos_segment_journal_pages++;
        }
    }
    mos_private_arm_pool(s);
    for(size_t i=0;i<s->pending;i++)s->dirty[s->queue[i]]=0;
    s->pending=0;
    s->flush_calls++;s->flush_ns+=mos_now()-mos_t.start;
    return 1;
}

/* These are the engine's existing public CUDA calls. The scope identifies its
 * host banks before RM registration, without decoding or changing a kernel. */
int cudaHostAlloc(void **pointer,size_t bytes,unsigned flags)
{
    typedef int (*fn)(void **,size_t,unsigned);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaHostAlloc");
    if (!real) return 999;
    int model=!inside && mos_model_caller(__builtin_return_address(0));
    size_t old=mos_host_scope_bytes;uintptr_t addr=mos_host_scope_address;uint64_t epoch=mos_host_scope_epoch;
    mos_host_scope_epoch=__atomic_add_fetch(&mos_host_next_epoch,1,__ATOMIC_RELAXED);
    mos_host_scope_bytes=bytes;mos_host_scope_address=0;
    int ret=real(pointer,bytes,flags);
    mos_host_claim(!ret?*pointer:NULL,bytes,mos_host_scope_epoch,!ret);
    mos_host_scope_bytes=old;mos_host_scope_address=addr;mos_host_scope_epoch=epoch;
    if(!ret && model)modelos_strata_model_range(1,1,*pointer,bytes);
    return ret;
}

int cudaMallocHost(void **pointer,size_t bytes)
{
    typedef int (*fn)(void **,size_t);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaMallocHost");
    if (!real) return 999;
    int model=!inside && mos_model_caller(__builtin_return_address(0));
    size_t old=mos_host_scope_bytes;uintptr_t addr=mos_host_scope_address;uint64_t epoch=mos_host_scope_epoch;
    mos_host_scope_epoch=__atomic_add_fetch(&mos_host_next_epoch,1,__ATOMIC_RELAXED);
    mos_host_scope_bytes=bytes;mos_host_scope_address=0;
    int ret=real(pointer,bytes);
    mos_host_claim(!ret?*pointer:NULL,bytes,mos_host_scope_epoch,!ret);
    mos_host_scope_bytes=old;mos_host_scope_address=addr;mos_host_scope_epoch=epoch;
    if(!ret && model)modelos_strata_model_range(1,1,*pointer,bytes);
    return ret;
}

int cudaHostRegister(void *pointer,size_t bytes,unsigned flags)
{
    typedef int (*fn)(void *,size_t,unsigned);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaHostRegister");
    if (!real) return 999;
    int model=!inside && mos_model_caller(__builtin_return_address(0));
    size_t old=mos_host_scope_bytes;uintptr_t addr=mos_host_scope_address;uint64_t epoch=mos_host_scope_epoch;
    mos_host_scope_epoch=__atomic_add_fetch(&mos_host_next_epoch,1,__ATOMIC_RELAXED);
    mos_host_scope_bytes=bytes;mos_host_scope_address=(uintptr_t)pointer;
    int ret=real(pointer,bytes,flags);
    mos_host_claim(pointer,bytes,mos_host_scope_epoch,!ret);
    mos_host_scope_bytes=old;mos_host_scope_address=addr;mos_host_scope_epoch=epoch;
    if(!ret && model)modelos_strata_model_range(1,1,pointer,bytes);
    return ret;
}

int cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,void *stream)
{
    typedef int (*fn)(void *,const void *,size_t,int,void *);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaMemcpyAsync");
    if (!real) return 999;
    if (kind==2) mos_segment_mark(dst,bytes,1);
    struct mos_transfer *transfer=mos_transfer_begin(src,bytes,kind);
    int ret=real(dst,src,bytes,kind,stream);
    mos_transfer_end(transfer);
    if (!ret && kind==0) mos_segment_mark(dst,bytes,0);
    if (!ret && !inside && (kind==1 || kind==3 || kind==4))mos_gpu_upload(dst,src,bytes,kind==1);
    return ret;
}

/* Native protocol boundaries use existing checkpoint and event schemas. */
int printf(const char *format,...)
{
    va_list ap;va_start(ap,format);
    if (!inside && format && (!strncmp(format,"READY",5)||!strncmp(format,"DONE",4)||!strncmp(format,"BDONE",5))) {
        l1_checkpoint(!strncmp(format,"READY",5)?"strata-ready":"strata-done");
    } else if (!inside && format && (!strncmp(format,"T ",2)||!strncmp(format,"BT ",3))) {
        int previous=inside;inside=1;pthread_mutex_lock(&lock);
        event(41,next_seq(),0,0,0,0,0,"strata-token",12);
        image_flush();pthread_mutex_unlock(&lock);inside=previous;
    }
    int ret=vfprintf(stdout,format,ap);va_end(ap);return ret;
}

int cudaGraphLaunch(void *graph,void *stream)
{
    typedef int (*fn)(void *,void *);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaGraphLaunch");
    if (!real) return 999;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(42,next_seq(),(uintptr_t)graph,(uintptr_t)stream,0,0,0,NULL,0);
    image_flush();pthread_mutex_unlock(&lock);inside=previous;
    int ret=real(graph,stream);
    previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(42,next_seq(),(uintptr_t)graph,(uintptr_t)stream,1,ret,0,NULL,0);
    image_flush();pthread_mutex_unlock(&lock);inside=previous;
    return ret;
}

void modelos_strata_graph_identity(void *graph,int layer,int tokens,const char *phase)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(43,next_seq(),(uintptr_t)graph,(uint64_t)layer,(uint64_t)tokens,0,0,phase,strlen(phase));
    pthread_mutex_unlock(&lock);inside=previous;
}

void modelos_strata_graph_key(void *graph,const int *key,size_t count,const char *phase)
{
    unsigned char bytes[2304];
    size_t name=strlen(phase);
    if(count>512 || name>256 || count*sizeof(int)+name>sizeof(bytes))_exit(210);
    if(count)memcpy(bytes,key,count*sizeof(int));
    memcpy(bytes+count*sizeof(int),phase,name);
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(44,next_seq(),(uintptr_t)graph,count,name,0,0,bytes,count*sizeof(int)+name);
    pthread_mutex_unlock(&lock);inside=previous;
}

void modelos_strata_dispatch(int phase,int64_t layer,const float *input,const int32_t *ids,
                            float *output,int64_t tokens,int64_t top,int64_t width)
{
    const uint64_t binding[4]={(uintptr_t)input,(uintptr_t)ids,(uintptr_t)output,(uint64_t)width};
    if(phase==1)modelos_strata_publish_cpu();
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(45,next_seq(),(uint64_t)layer,(uint64_t)tokens,(uint64_t)top,phase,0,binding,sizeof(binding));
    image_flush();pthread_mutex_unlock(&lock);inside=previous;
}

/* Only placement metadata is retained: no weight-bank shadow. */
static uint64_t mos_tier_last[48][20+512*3];
static unsigned char mos_tier_valid[48];
void modelos_strata_tier_map(int64_t layer,int64_t count,const uint64_t *shape,
                            size_t words,const uint64_t *tiers)
{
    if(layer<0 || layer>=48 || count!=512 || words!=20)_exit(218);
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    uint64_t *last=mos_tier_last[layer];
    if(!mos_tier_valid[layer] || memcmp(last,shape,20*8) || memcmp(last+20,tiers,512*3*8)){
        memcpy(last,shape,20*8);memcpy(last+20,tiers,512*3*8);mos_tier_valid[layer]=1;
        event(50,next_seq(),(uint64_t)layer,(uint64_t)count,words,0,0,last,sizeof(mos_tier_last[0]));
    }
    pthread_mutex_unlock(&lock);inside=previous;
}

/* CPU-only qualification uses the identical bank and journal implementation. */
uint64_t modelos_strata_test_bank(void *pointer,size_t bytes)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    uint64_t epoch=__atomic_add_fetch(&mos_host_next_epoch,1,__ATOMIC_RELAXED);
    mos_host_scope_epoch=epoch;
    mos_host_scope_bytes=bytes;mos_host_scope_address=(uintptr_t)pointer;
    uint64_t id=image_cpu_view((uintptr_t)pointer,bytes);
    mos_host_scope_bytes=0;mos_host_scope_address=0;
    pthread_mutex_unlock(&lock);
    mos_host_claim(pointer,bytes,epoch,1);mos_host_scope_epoch=0;
    inside=previous;return id;
}

void modelos_strata_test_checkpoint(uint64_t id)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    mos_segment_flush(id,next_seq(),1);image_flush();
    pthread_mutex_unlock(&lock);inside=previous;
}

void modelos_strata_test_fence(uint64_t id)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    mos_segment_flush(id,next_seq(),0);image_flush();
    pthread_mutex_unlock(&lock);inside=previous;
}

void modelos_strata_segment_stats(uint64_t *values)
{
    values[0]=mos_segment_bank_bytes;values[1]=mos_segment_shadow_peak;
    values[2]=mos_segment_journal_pages;values[3]=mos_segment_checkpoint_pages;
}

void modelos_strata_private_stats(uint64_t *values)
{ values[0]=mos_private_faults;values[1]=mos_private_fence_pages; }

void modelos_strata_reference_stats(uint64_t *values)
{
    values[0]=mos_segment_reference_pages;
    values[1]=mos_segment_reference_bytes;
    values[2]=mos_segment_payload_bytes;
}

/* Immutable GPU uploads retain the file identity of the existing host bytes.
 * The ordinary production DMA checkpoint still reads the GPU and verifies its
 * hash. A stale origin or a GPU transformation falls back to a raw page. Thus
 * capture neither duplicates all resident weights nor trusts sampled outputs.
 * Sorted upload intervals keep checkpoint lookup logarithmic, without a shadow
 * copy or a per-doorbell GPU-weight scan. Edges and unknown writes invalidate.
 */
#define MOS_GPU_SPANS 65536
struct mos_gpu_hashes { uint64_t *hash; unsigned references; };
struct mos_gpu_span {
    uint64_t start,end,file_offset,hash_offset;
    unsigned file;
    struct mos_gpu_hashes *owner;
};
static struct mos_gpu_span mos_gpu_spans[MOS_GPU_SPANS],mos_gpu_next[MOS_GPU_SPANS];
static unsigned mos_gpu_count;
static uint64_t mos_gpu_uploaded,mos_gpu_known,mos_gpu_refs,mos_gpu_miss,mos_gpu_changed;

static void mos_gpu_append(unsigned *count,struct mos_gpu_span span)
{
    if(span.start==span.end)return;
    if(*count==MOS_GPU_SPANS)_exit(212);
    mos_gpu_next[(*count)++]=span;
    if(span.owner)span.owner->references++;
}

/* Caller owns the recorder lock. Replace only the touched page interval. */
static void mos_gpu_replace(uint64_t lo,uint64_t hi,const struct mos_gpu_span *value)
{
    unsigned n=0,inserted=0;
    for(unsigned i=0;i<mos_gpu_count;i++){
        struct mos_gpu_span span=mos_gpu_spans[i];
        if(span.end<=lo){mos_gpu_append(&n,span);continue;}
        if(span.start<lo){struct mos_gpu_span left=span;left.end=lo;mos_gpu_append(&n,left);}
        if(!inserted){if(value)mos_gpu_append(&n,*value);inserted=1;}
        if(span.end>hi){
            if(span.start<hi){
                span.file_offset+=hi-span.start;
                span.hash_offset+=(hi-span.start)/4096;
                span.start=hi;
            }
            mos_gpu_append(&n,span);
        }
    }
    if(!inserted && value)mos_gpu_append(&n,*value);
    for(unsigned i=0;i<mos_gpu_count;i++){
        struct mos_gpu_hashes *owner=mos_gpu_spans[i].owner;
        if(owner && !--owner->references){free(owner->hash);free(owner);}
    }
    memcpy(mos_gpu_spans,mos_gpu_next,n*sizeof(*mos_gpu_spans));mos_gpu_count=n;
}

static int mos_gpu_file(uintptr_t source,size_t bytes,unsigned *file,uint64_t *offset)
{
    FILE *maps_file=fopen("/proc/self/maps","r");
    char line[2048],path[1024]={0},permissions[5];
    if(maps_file){
        while(fgets(line,sizeof(line),maps_file)){
            unsigned long long lo,hi,at;int consumed=0;
            if(sscanf(line,"%llx-%llx %4s %llx %*s %*s %n",&lo,&hi,permissions,&at,&consumed)!=4)continue;
            if(source<lo || source>=hi || bytes>hi-source || permissions[0]!='r' || permissions[1]=='w')continue;
            char *name=line+consumed;name[strcspn(name,"\n")]=0;
            if(!mos_model_path(name))break;
            if(strlen(name)>=sizeof(path))break;
            strcpy(path,name);*offset=at+source-lo;break;
        }
        fclose(maps_file);
    }
    struct stat st;
    if(!path[0] || stat(path,&st) || st.st_size<0 || *offset>(uint64_t)st.st_size || bytes>(uint64_t)st.st_size-*offset)return 0;
    for(unsigned i=0;i<mos_file_count;i++)
        if(!strcmp(path,mos_files[i].path) && mos_files[i].bytes==(uint64_t)st.st_size){*file=i+1;return 1;}
    if(mos_file_count==128)_exit(211);
    unsigned i=mos_file_count++;strcpy(mos_files[i].path,path);mos_files[i].bytes=(uint64_t)st.st_size;*file=i+1;
    event(46,next_seq(),*file,(uint64_t)st.st_size,0,0,0,path,strlen(path));return 1;
}

/* Bounded provenance for ordinary startup staging. Dropping an old entry
 * only loses deduplication. GPU upload rechecks the immutable file bytes, so
 * unobserved heap reuse or writes cannot turn into a false file reference. */
static struct {uintptr_t start,end;unsigned file;uint64_t offset;} mos_cpu_origins[8192];
static unsigned mos_cpu_origin_next;
static int mos_gpu_file_fds[128];
static void mos_cpu_origin(uintptr_t start,size_t bytes,unsigned file,uint64_t offset)
{
    unsigned i=mos_cpu_origin_next++%8192;
    mos_cpu_origins[i]=(typeof(mos_cpu_origins[0])){start,start+bytes,file,offset};
}
static int mos_cpu_source(uintptr_t pointer,unsigned *file,uint64_t *offset)
{
    unsigned n=mos_cpu_origin_next<8192?mos_cpu_origin_next:8192;
    for(unsigned k=0;k<n;k++){
        unsigned i=(mos_cpu_origin_next-1-k)%8192;
        if(pointer>=mos_cpu_origins[i].start && pointer<mos_cpu_origins[i].end &&
           4096<=mos_cpu_origins[i].end-pointer){
            *file=mos_cpu_origins[i].file;
            *offset=mos_cpu_origins[i].offset+pointer-mos_cpu_origins[i].start;
            return 1;
        }
    }
    return 0;
}
/* One small file window, reused for adjacent pages in this upload. The model
 * mount is read-only; the readback hash is still verified separately on GPU. */
static int mos_gpu_file_hash(unsigned file,uint64_t offset,uint64_t *hash,
                            void **view,size_t *length,unsigned *current,uint64_t *base)
{
    if(!file || file>mos_file_count || offset>mos_files[file-1].bytes ||
       4096>mos_files[file-1].bytes-offset)return 0;
    if(!*view || *current!=file || offset<*base || offset-*base+4096>*length){
        if(*view)real_munmap(*view,*length);
        *view=NULL;
        int *cached=&mos_gpu_file_fds[file-1];
        if(!*cached){
            int fd=syscall(SYS_openat,AT_FDCWD,mos_files[file-1].path,O_RDONLY|O_CLOEXEC,0);
            if(fd<0)return 0;
            *cached=fd+1;
        }
        *base=offset&~4095ULL;*current=file;
        uint64_t available=mos_files[file-1].bytes-*base;
        *length=available<(1ULL<<20)?(size_t)available:(1U<<20);
        void *mapped=real_mmap(NULL,*length,PROT_READ,MAP_PRIVATE,*cached-1,*base);
        if(mapped==MAP_FAILED)return 0;
        *view=mapped;
    }
    *hash=image_hash((const unsigned char *)*view+offset-*base,4096);return 1;
}

static void mos_gpu_upload(void *destination,const void *source,size_t bytes,int host)
{
    MOS_TIMER(3);
    uintptr_t dst=(uintptr_t)destination,src=(uintptr_t)source;
    if(!bytes || bytes>UINTPTR_MAX-dst || (host && bytes>UINTPTR_MAX-src))return;
    uint64_t lo=dst&~4095ULL,hi=(dst+bytes+4095)&~4095ULL;
    if(hi<lo)return;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    mos_gpu_uploaded+=host?bytes:0;
    mos_gpu_replace(lo,hi,NULL);
    uint64_t first=(dst+4095)&~4095ULL,last=(dst+bytes)&~4095ULL;
    if(!host || first>=last)goto out;
    size_t pages=(last-first)/4096,shift=first-dst;
    unsigned file=0;uint64_t offset=0;
    struct mos_host_segment *bank=NULL;
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(s->bank && src>=s->address && src-s->address<s->bytes && bytes<=s->bytes-(src-s->address)){bank=s;break;}
    }
    if(!bank && !mos_gpu_file(src+shift,last-first,&file,&offset)){
        unsigned probe;uint64_t at;
        if(!mos_cpu_source(src+shift,&probe,&at))goto out;
    }
    struct mos_gpu_hashes *owner=calloc(1,sizeof(*owner));
    if(!owner)_exit(213);
    owner->hash=calloc(pages,sizeof(*owner->hash));owner->references=1;
    if(!owner->hash)_exit(213);
    struct mos_gpu_span run={0};
    void *view=NULL;size_t view_bytes=0;unsigned view_file=0;uint64_t view_base=0;
    for(size_t p=0;p<pages;p++){
        unsigned f=file;uint64_t at=offset+p*4096;
        if(bank){
            size_t rel=src+shift+p*4096-bank->address,index=rel/4096,end=(rel+4095)/4096;
            f=bank->file[index];at=bank->file_offset[index]+rel%4096;
            if(!f || bank->file[end]!=f || bank->file_offset[end]!=bank->file_offset[index]+(end-index)*4096)f=0;
        }
        if(!bank && !file)mos_cpu_source(src+shift+p*4096,&f,&at);
        uint64_t source_hash=image_hash((const unsigned char *)source+shift+p*4096,4096),file_hash=0;
        if(f && (!mos_gpu_file_hash(f,at,&file_hash,&view,&view_bytes,&view_file,&view_base) || file_hash!=source_hash))f=0;
        uint64_t address=first+p*4096;
        if(run.file && (!f || f!=run.file || at!=run.file_offset+address-run.start)){
            mos_gpu_replace(run.start,run.end,&run);memset(&run,0,sizeof(run));
        }
        if(!f)continue;
        owner->hash[p]=source_hash;mos_gpu_known++;
        if(!run.file)run=(struct mos_gpu_span){address,address,at,p,f,owner};
        run.end=address+4096;
    }
    if(run.file)mos_gpu_replace(run.start,run.end,&run);
    if(view)real_munmap(view,view_bytes);
    if(!--owner->references){free(owner->hash);free(owner);}
out:
    pthread_mutex_unlock(&lock);inside=previous;
}

static int mos_gpu_reference(uint64_t seq,uint64_t address,uint64_t mirror,uint64_t offset,uint64_t hash,unsigned bytes)
{
    if(bytes!=4096 || address%4096)return 0;
    unsigned lo=0,hi=mos_gpu_count;
    while(lo<hi){unsigned mid=lo+(hi-lo)/2;if(mos_gpu_spans[mid].end<=address)lo=mid+1;else hi=mid;}
    if(lo==mos_gpu_count){mos_gpu_miss++;return 0;}
    struct mos_gpu_span *span=&mos_gpu_spans[lo];
    if(address<span->start || address+bytes>span->end){mos_gpu_miss++;return 0;}
    if(span->owner->hash[span->hash_offset+(address-span->start)/4096]!=hash){mos_gpu_changed++;return 0;}
    const uint64_t reference[2]={span->file_offset+address-span->start,hash};
    event(48,seq,address,mirror,offset,span->file,0,reference,sizeof(reference));mos_gpu_refs++;return 1;
}

int cudaMemcpy(void *dst,const void *src,size_t bytes,int kind)
{
    typedef int (*fn)(void *,const void *,size_t,int);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaMemcpy");if(!real)return 999;
    struct mos_transfer *transfer=mos_transfer_begin(src,bytes,kind);
    int ret=real(dst,src,bytes,kind);
    mos_transfer_end(transfer);
    if(!ret && !inside && (kind==1 || kind==3 || kind==4))mos_gpu_upload(dst,src,bytes,kind==1);
    if(!ret && !inside && (kind==0 || kind==2))mos_segment_mark(dst,bytes,kind==2);
    return ret;
}

void modelos_strata_test_gpu_upload(void *destination,const void *source,size_t bytes,int host)
{ mos_gpu_upload(destination,source,bytes,host); }
int modelos_strata_test_gpu_reference(uint64_t address,const unsigned char *bytes)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    int result=mos_gpu_reference(next_seq(),address,4096,address-0x400000000ULL,image_hash(bytes,4096),4096);
    image_flush();pthread_mutex_unlock(&lock);inside=previous;return result;
}

/* Batch transfers infer direction. Inspect the current CPU VMA without a
 * CUDA runtime query that could disturb its last-error state. Provenance is
 * still verified against immutable file bytes and the real GPU checkpoint. */
static int mos_source_readable(const void *source,size_t bytes)
{
    uintptr_t address=(uintptr_t)source;
    if(!bytes || bytes>UINTPTR_MAX-address)return 0;
    FILE *file=fopen("/proc/self/maps","r");if(!file)return 0;
    char line[2048],permissions[5];int found=0;
    while(fgets(line,sizeof(line),file)){
        unsigned long long lo,hi;
        if(sscanf(line,"%llx-%llx %4s",&lo,&hi,permissions)!=3)continue;
        if(address>=lo && address<hi && bytes<=hi-address && permissions[0]=='r'){found=1;break;}
    }
    fclose(file);return found;
}
int cudaMemcpyBatchAsync(void *const *dst,const void *const *src,const size_t *sizes,size_t count,
                        void *attributes,size_t *indices,size_t attributes_count,void *stream)
{
    typedef int (*fn)(void *const *,const void *const *,const size_t *,size_t,void *,size_t *,size_t,void *);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaMemcpyBatchAsync");if(!real)return 999;
    int ret=real(dst,src,sizes,count,attributes,indices,attributes_count,stream);
    if(!ret && !inside){
        for(size_t i=0;i<count;i++){
            int host=mos_source_readable(src[i],sizes[i]);
            if(mos_source_readable(dst[i],sizes[i]))mos_segment_mark(dst[i],sizes[i],!host);
            mos_gpu_upload(dst[i],src[i],sizes[i],host);
        }
    }
    return ret;
}
static void mos_capture_progress(void)
{
    unsigned chosen[5]={0};
    for(unsigned k=0;k<5;k++){
        unsigned best=0;
        for(unsigned id=1;id<8193;id++){
            int used=0;for(unsigned n=0;n<k;n++)used|=chosen[n]==id;
            if(!used && mos_segments[id].flush_ns>mos_segments[best].flush_ns)best=id;
        }
        if(!best)break;chosen[k]=best;
        struct mos_host_segment *s=&mos_segments[best];
        fprintf(stderr,"STRATA_CAPTURE_BANK id=%u address=%llx bytes=%zu calls=%llu ns=%llu private_pages=%zu watched_pages=%zu fence_pages=%llu owned_pages=%zu pending_scope=%llu\n",
            best,(unsigned long long)s->address,s->bytes,(unsigned long long)s->flush_calls,(unsigned long long)s->flush_ns,
            s->private_count,s->watch_pages,(unsigned long long)s->fence_pages,s->owned_pages,(unsigned long long)s->pending_scope);
    }
    fprintf(stderr,"STRATA_CAPTURE_WATCH faults=%llu fence_pages=%llu\n",(unsigned long long)mos_private_faults,(unsigned long long)mos_private_fence_pages);
}
static void mos_capture_stats(void)
{
    fprintf(stderr,"STRATA_CAPTURE_PRIVATE faults=%llu fence_pages=%llu\n",(unsigned long long)mos_private_faults,(unsigned long long)mos_private_fence_pages);
    fprintf(stderr,"STRATA_CAPTURE_STAGING refs=%llu bytes=%llu\n",(unsigned long long)mos_staging_refs,(unsigned long long)mos_staging_bytes);
    for(unsigned k=0;k<64;k++)if(mos_record_count[k])fprintf(stderr,"STRATA_CAPTURE_RECORD kind=%u count=%llu bytes=%llu\n",k,(unsigned long long)mos_record_count[k],(unsigned long long)mos_record_bytes[k]);
    fprintf(stderr,"STRATA_CAPTURE_GPU uploads_bytes=%llu source_file_pages=%llu references=%llu unknown_pages=%llu changed_pages=%llu\n",
        (unsigned long long)mos_gpu_uploaded,(unsigned long long)mos_gpu_known,
        (unsigned long long)mos_gpu_refs,(unsigned long long)mos_gpu_miss,(unsigned long long)mos_gpu_changed);
}

/* pread/fread already know the immutable source offset. Preserve that identity
 * through production startup staging even when no source mmap is retained. */
static void mos_file_source(int fd,void *destination,size_t bytes,uint64_t offset)
{
    if(bytes<4096)return;
    int previous=inside;inside=1;
    char link[64],path[1024];snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);
    ssize_t n=readlink(link,path,sizeof(path)-1);
    if(n<=0 || n>=(ssize_t)sizeof(path)-1){inside=previous;return;}
    path[n]=0;struct stat st;
    int flags=fcntl(fd,F_GETFL);
    if(!mos_model_path(path) || flags<0 || (flags&O_ACCMODE)!=O_RDONLY || fstat(fd,&st) ||
       !S_ISREG(st.st_mode) || offset>(uint64_t)st.st_size || bytes>(uint64_t)st.st_size-offset){inside=previous;return;}
    pthread_mutex_lock(&lock);
    unsigned file=0;
    for(unsigned i=0;i<mos_file_count;i++)
        if(!strcmp(path,mos_files[i].path) && mos_files[i].bytes==(uint64_t)st.st_size){file=i+1;break;}
    if(!file){
        if(mos_file_count==128)_exit(211);
        unsigned i=mos_file_count++;strcpy(mos_files[i].path,path);mos_files[i].bytes=(uint64_t)st.st_size;file=i+1;
        event(46,next_seq(),file,(uint64_t)st.st_size,0,0,0,path,strlen(path));
    }
    uintptr_t dst=(uintptr_t)destination;mos_cpu_origin(dst,bytes,file,offset);
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(!s->bank || dst>=s->address+s->bytes || s->address>=dst+bytes)continue;
        size_t first=dst>s->address?(dst-s->address+4095)/4096:0;
        size_t last=(dst+bytes<s->address+s->bytes?dst+bytes-s->address:s->bytes)/4096;
        for(size_t page=first;page<last;page++){s->file[page]=file;s->file_offset[page]=offset+s->address+page*4096-dst;}
    }
    pthread_mutex_unlock(&lock);inside=previous;
}

/* Ownership follows the successful public CUDA allocation, not driver
 * allocations incidentally created inside that call. Semaphore pools remain
 * bounded private state; only whole application-owned pages require journals.
 */
static struct {uintptr_t address;size_t bytes;int active;} mos_host_owners[8192];
static unsigned mos_host_owner_limit;
static unsigned char mos_host_refresh[8193];
static void mos_host_reindex(uint64_t epoch)
{
    MOS_TIMER(4);
    uint64_t private_bytes=mos_segment_shadow_bytes;
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(!s->bytes)continue;
        if(mos_host_refresh[id] || (epoch && s->pending_scope==epoch)){
            mos_private_disarm(s);
            s->private_count=0;
            for(size_t p=0;p<s->pages;p++){
                s->private_slot[p]=0;
                if(!s->owned[p]){
                    s->private_pages[s->private_count++]=(uint32_t)p;
                    s->private_slot[p]=(uint32_t)s->private_count;
                }
            }
            s->bank=s->owned_pages!=0;
            if(s->pending_scope==epoch)s->pending_scope=0;
            mos_host_refresh[id]=2;
        }
        if(!s->pending_scope)private_bytes+=s->private_count*4096;
    }
    if(private_bytes>MOS_MUTABLE_LIMIT){
        fprintf(stderr,"STRATA_CAPTURE_PRIVATE_LIMIT bytes=%llu\n",(unsigned long long)private_bytes);
        _exit(204);
    }
    for(unsigned id=1;id<8193;id++)if(mos_host_refresh[id]==2){
        struct mos_host_segment *s=&mos_segments[id];
        mos_private_shadow_bytes-=s->private_shadow_bytes;
        free(s->private_previous);free(s->private_valid);
        s->private_shadow_bytes=s->pending_scope?0:s->private_count*4096;
        s->private_previous=s->private_shadow_bytes?malloc(s->private_shadow_bytes):NULL;
        s->private_valid=s->private_shadow_bytes?calloc(s->private_count,1):NULL;
        if(s->private_shadow_bytes && (!s->private_previous || !s->private_valid))_exit(203);
        mos_private_shadow_bytes+=s->private_shadow_bytes;
        uint64_t total=mos_segment_shadow_bytes+mos_private_shadow_bytes;
        if(total>mos_segment_shadow_peak)mos_segment_shadow_peak=total;
        mos_host_refresh[id]=0;
    }
}
static void mos_host_change(uintptr_t address,size_t bytes,int add)
{
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(!s->bytes || address>=s->address+s->bytes || s->address>=address+bytes)continue;
        size_t first=address>s->address?(address-s->address+4095)/4096:0;
        size_t end=(address+bytes<s->address+s->bytes?address+bytes-s->address:s->bytes)/4096;
        for(size_t p=first;p<end;p++){
            if(add){
                if(s->owned[p]==UINT16_MAX)_exit(214);
                if(!s->owned[p]++){s->owned_pages++;mos_segment_bank_bytes+=4096;}
            }else if(s->owned[p] && !--s->owned[p]){s->owned_pages--;mos_segment_bank_bytes-=4096;}
        }
        mos_host_refresh[id]=1;
    }
}
static void mos_host_claim(void *pointer,size_t bytes,uint64_t epoch,int success)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    uintptr_t address=(uintptr_t)pointer;
    if(success && pointer && bytes && bytes<=UINTPTR_MAX-address){
        unsigned slot=8192,found=0;
        for(unsigned i=0;i<8192;i++){
            if(mos_host_owners[i].active && mos_host_owners[i].address==address){found=1;break;}
            if(!mos_host_owners[i].active && slot==8192)slot=i;
        }
        if(!found){
            if(slot==8192)_exit(214);
            /* Promote a coarse driver view that contains a large application
             * suballocation. The old byte shadow is no longer necessary. */
            for(unsigned i=0;i<8192;i++)if(maps[i].p && maps[i].id<8193 && image_host_maps[maps[i].id] &&
                maps[i].size>=(1ULL<<20) && !mos_segments[maps[i].id].bytes &&
                address<(uintptr_t)maps[i].p+maps[i].size && (uintptr_t)maps[i].p<address+bytes){
                uint64_t id=maps[i].id;
                mos_segment_shadow_bytes-=mos_small_segments[id];mos_small_segments[id]=0;
                free(image_host_previous[id]);image_host_previous[id]=NULL;
                uintptr_t old=mos_host_scope_address;size_t n=mos_host_scope_bytes;
                mos_host_scope_address=address;mos_host_scope_bytes=bytes;
                if(!mos_segment_attach(id,(uintptr_t)maps[i].p,maps[i].size))_exit(214);
                mos_host_scope_address=old;mos_host_scope_bytes=n;
            }
            mos_host_owners[slot]=(typeof(mos_host_owners[0])){address,bytes,1};
            if(slot+1>mos_host_owner_limit)__atomic_store_n(&mos_host_owner_limit,slot+1,__ATOMIC_RELEASE);
            mos_host_change(address,bytes,1);
        }
    }
    mos_host_reindex(epoch);pthread_mutex_unlock(&lock);inside=previous;
}
static void mos_host_release(void *pointer)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    mos_role_retire(pointer);
    for(unsigned i=0;i<8192;i++)if(mos_host_owners[i].active && mos_host_owners[i].address==(uintptr_t)pointer){
        mos_host_change(mos_host_owners[i].address,mos_host_owners[i].bytes,0);
        mos_host_owners[i].active=0;break;
    }
    mos_host_reindex(0);pthread_mutex_unlock(&lock);inside=previous;
}
int cudaFreeHost(void *pointer)
{
    typedef int (*fn)(void *);fn real=(fn)dlsym(RTLD_NEXT,"cudaFreeHost");if(!real)return 999;
    int ret=real(pointer);if(!ret){mos_host_release(pointer);modelos_strata_model_range(0,1,pointer,0);}return ret;
}
int cudaHostUnregister(void *pointer)
{
    typedef int (*fn)(void *);fn real=(fn)dlsym(RTLD_NEXT,"cudaHostUnregister");if(!real)return 999;
    int ret=real(pointer);if(!ret){mos_host_release(pointer);modelos_strata_model_range(0,1,pointer,0);}return ret;
}

uint64_t modelos_strata_test_private(void *pointer,size_t bytes)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    uint64_t epoch=__atomic_add_fetch(&mos_host_next_epoch,1,__ATOMIC_RELAXED);
    mos_host_scope_epoch=epoch;mos_host_scope_bytes=bytes;mos_host_scope_address=0;
    uint64_t id=image_cpu_view((uintptr_t)pointer,bytes);
    mos_host_scope_bytes=0;
    pthread_mutex_unlock(&lock);mos_host_claim(NULL,0,epoch,0);mos_host_scope_epoch=0;
    inside=previous;return id;
}

static int mos_host_destination(const void *pointer,size_t bytes)
{
    if(!__atomic_load_n(&mos_host_owner_limit,__ATOMIC_ACQUIRE))return 0;
    uintptr_t start=(uintptr_t)pointer;
    if(!bytes || bytes>UINTPTR_MAX-start)return 0;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    int found=0;
    for(unsigned i=0;i<mos_host_owner_limit;i++){
        if(mos_host_owners[i].active && start<mos_host_owners[i].address+mos_host_owners[i].bytes &&
           mos_host_owners[i].address<start+bytes){found=1;break;}
    }
    pthread_mutex_unlock(&lock);inside=previous;return found;
}

void modelos_strata_test_flush(void)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);image_flush();pthread_mutex_unlock(&lock);
    mos_output_sync();inside=previous;
}

void modelos_strata_test_pool(uint64_t id)
{
    if(!id || id>=8193 || mos_segments[id].owned_pages)_exit(216);
    mos_private_disarm(&mos_segments[id]);mos_uvm_pool(id);
    mos_segments[id].watch_policy=2; /* CPU fixture has no NVIDIA VMA. */
}

void modelos_strata_test_userd(uint64_t id,size_t offset)
{
    if(!id || id>=8193 || offset%4096 || offset+4096>mos_segments[id].bytes || image_userd_view_count==512)_exit(216);
    uint64_t page=mos_segments[id].address+offset;
    image_userd_views[image_userd_view_count++]=(typeof(image_userd_views[0])){id,page,page+0x8c,0,1};
}
