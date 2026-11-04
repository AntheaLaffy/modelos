/* SPDX-License-Identifier: MIT
 * Appended to the existing production recorder, not a replacement GPU tracer.
 * Large explicit CUDA host buffers use a source write journal and page hashes.
 * Closed-driver command buffers retain the old bounded scan. Full checkpoints
 * validate journal coverage; an unjournaled change fails capture, never silently
 * omits state. No arithmetic or GPU instruction is introduced here.
 */
#include <sys/stat.h>
#define MOS_BANK_MIN (32ULL << 20)
#define MOS_MUTABLE_LIMIT (256ULL << 20)
struct mos_host_segment {
    uintptr_t address;
    size_t bytes, pages, pending;
    uint64_t *hash;
    uint32_t *queue;
    unsigned char *dirty, *known, *gpu_output;
    uint32_t *file;
    uint64_t *file_offset;
    int bank;
};
static struct mos_host_segment mos_segments[8193];
static size_t mos_small_segments[8193];
static __thread size_t mos_host_scope_bytes;
static __thread uintptr_t mos_host_scope_address;
static uint64_t mos_segment_shadow_bytes, mos_segment_bank_bytes;
static uint64_t mos_segment_shadow_peak;
static uint64_t mos_segment_journal_pages, mos_segment_checkpoint_pages;
static uint64_t mos_segment_reference_pages, mos_segment_reference_bytes, mos_segment_payload_bytes;
static struct { char path[1024]; uint64_t bytes; } mos_files[128];
static unsigned mos_file_count;

static int mos_segment_attach(uint64_t id, uintptr_t address, size_t bytes)
{
    int explicit_host = mos_host_scope_bytes && bytes<=mos_host_scope_bytes+8192 &&
        (!mos_host_scope_address || (address<mos_host_scope_address+mos_host_scope_bytes &&
                                    mos_host_scope_address<address+bytes));
    /* Staging rings allocate many separate ~3 MiB registered buffers. They
     * also need journals: aggregate full shadows/scans would recreate the
     * original problem even though each buffer is below the bank threshold. */
    if (bytes < MOS_BANK_MIN && !(explicit_host && bytes >= (1ULL<<20))) {
        if (mos_segment_shadow_bytes + bytes > MOS_MUTABLE_LIMIT) {
            event(9,next_seq(),address,bytes,id,-1,E2BIG,NULL,0);
            _exit(201);
        }
        mos_segment_shadow_bytes += bytes;
        if (id>=8193) _exit(202);
        mos_small_segments[id]=bytes;
        if(mos_segment_shadow_bytes>mos_segment_shadow_peak)mos_segment_shadow_peak=mos_segment_shadow_bytes;
        return 0;
    }
    if (id >= 8193) _exit(202);
    struct mos_host_segment *s = &mos_segments[id];
    s->address=address;s->bytes=bytes;s->pages=(bytes+4095)/4096;
    s->hash=calloc(s->pages,sizeof(*s->hash));
    s->queue=calloc(s->pages,sizeof(*s->queue));
    s->dirty=calloc(s->pages,1);s->known=calloc(s->pages,1);
    s->gpu_output=calloc(s->pages,1);
    s->file=calloc(s->pages,sizeof(*s->file));
    s->file_offset=calloc(s->pages,sizeof(*s->file_offset));
    if (!s->hash||!s->queue||!s->dirty||!s->known||!s->gpu_output||!s->file||!s->file_offset) _exit(203);
    s->bank=explicit_host;
    if (s->bank) mos_segment_bank_bytes+=bytes;
    /* Unknown large imports may be private driver state. Bound their scan;
     * Strata's bank annotations must exist before a larger range is used. */
    if (!s->bank && bytes>MOS_MUTABLE_LIMIT) {
        event(9,next_seq(),address,bytes,id,-1,ENOTSUP,NULL,0);
        _exit(204);
    }
    return 1;
}

static void mos_segment_retire(uint64_t id)
{
    if (id>=8193) return;
    struct mos_host_segment *s=&mos_segments[id];
    mos_segment_shadow_bytes-=mos_small_segments[id];mos_small_segments[id]=0;
    if(s->bank)mos_segment_bank_bytes-=s->bytes;
    free(s->hash);free(s->queue);free(s->dirty);free(s->known);free(s->gpu_output);
    free(s->file);free(s->file_offset);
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
    if(!relevant){inside=previous;return;}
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
            if(strncmp(name,"/model/",7) && strcmp(name,"/var/tmp/modelos-disk-tier/pack-9b70ad3f.raw"))break;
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
    if(ret>0&&!inside)mos_segment_mark(dst,(size_t)ret,0);
    return ret;
}

size_t fread(void *dst,size_t bytes,size_t count,FILE *file)
{
    typedef size_t (*fn)(void *,size_t,size_t,FILE *);
    fn real=(fn)dlsym(RTLD_NEXT,"fread");
    if(!real){errno=ENOSYS;return 0;}
    size_t ret=real(dst,bytes,count,file);
    if(ret&&!inside)mos_segment_mark(dst,bytes*ret,0);
    return ret;
}

static void mos_segment_page(uint64_t id,size_t page,uint64_t seq,int full)
{
    struct mos_host_segment *s=&mos_segments[id];
    size_t offset=page*4096;
    unsigned n=s->bytes-offset<4096?s->bytes-offset:4096;
    unsigned char data[4096];
    int signal=probe_page(data,(void *)(s->address+offset),n);
    if (signal) {probing=0;event(9,seq,s->address+offset,n,id,-1,signal,NULL,0);_exit(205);}
    uint64_t hash=image_hash(data,n);
    if (s->known[page] && s->hash[page]==hash) return;
    if (full && s->known[page] && !s->dirty[page] && !s->gpu_output[page] && s->bank) {
        event(9,seq,s->address+offset,n,id,-1,ENODATA,NULL,0);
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
    s->known[page]=1;s->hash[page]=hash;
}

static int mos_segment_flush(uint64_t id,uint64_t seq,int full)
{
    if (id>=8193 || !mos_segments[id].bytes) return 0;
    struct mos_host_segment *s=&mos_segments[id];
    if (full || !s->bank) {
        for (size_t page=0;page<s->pages;page++) {
            mos_segment_page(id,page,seq,full);
            mos_segment_checkpoint_pages++;
        }
    } else {
        for (size_t i=0;i<s->pending;i++) {
            mos_segment_page(id,s->queue[i],seq,0);
            mos_segment_journal_pages++;
        }
    }
    for(size_t i=0;i<s->pending;i++)s->dirty[s->queue[i]]=0;
    s->pending=0;
    return 1;
}

/* These are the engine's existing public CUDA calls. The scope identifies its
 * host banks before RM registration, without decoding or changing a kernel. */
int cudaHostAlloc(void **pointer,size_t bytes,unsigned flags)
{
    typedef int (*fn)(void **,size_t,unsigned);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaHostAlloc");
    if (!real) return 999;
    size_t old=mos_host_scope_bytes;uintptr_t addr=mos_host_scope_address;
    mos_host_scope_bytes=bytes;mos_host_scope_address=0;
    int ret=real(pointer,bytes,flags);
    mos_host_scope_bytes=old;mos_host_scope_address=addr;
    return ret;
}

int cudaMallocHost(void **pointer,size_t bytes)
{
    typedef int (*fn)(void **,size_t);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaMallocHost");
    if (!real) return 999;
    size_t old=mos_host_scope_bytes;uintptr_t addr=mos_host_scope_address;
    mos_host_scope_bytes=bytes;mos_host_scope_address=0;
    int ret=real(pointer,bytes);
    mos_host_scope_bytes=old;mos_host_scope_address=addr;
    return ret;
}

int cudaHostRegister(void *pointer,size_t bytes,unsigned flags)
{
    typedef int (*fn)(void *,size_t,unsigned);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaHostRegister");
    if (!real) return 999;
    size_t old=mos_host_scope_bytes;uintptr_t addr=mos_host_scope_address;
    mos_host_scope_bytes=bytes;mos_host_scope_address=(uintptr_t)pointer;
    int ret=real(pointer,bytes,flags);
    mos_host_scope_bytes=old;mos_host_scope_address=addr;
    return ret;
}

int cudaMemcpyAsync(void *dst,const void *src,size_t bytes,int kind,void *stream)
{
    typedef int (*fn)(void *,const void *,size_t,int,void *);
    fn real=(fn)dlsym(RTLD_NEXT,"cudaMemcpyAsync");
    if (!real) return 999;
    if (kind==2) mos_segment_mark(dst,bytes,1);
    int ret=real(dst,src,bytes,kind,stream);
    if (!ret && kind==0) mos_segment_mark(dst,bytes,0);
    return ret;
}

/* Native protocol boundaries use existing checkpoint and event schemas. */
int printf(const char *format,...)
{
    va_list ap;va_start(ap,format);
    if (!inside && format && (!strncmp(format,"READY",5)||!strncmp(format,"DONE",4))) {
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
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(45,next_seq(),(uint64_t)layer,(uint64_t)tokens,(uint64_t)top,phase,0,binding,sizeof(binding));
    image_flush();pthread_mutex_unlock(&lock);inside=previous;
}

/* CPU-only qualification uses the identical bank and journal implementation. */
uint64_t modelos_strata_test_bank(void *pointer,size_t bytes)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    mos_host_scope_bytes=bytes;mos_host_scope_address=(uintptr_t)pointer;
    uint64_t id=image_cpu_view((uintptr_t)pointer,bytes);
    mos_host_scope_bytes=0;mos_host_scope_address=0;
    pthread_mutex_unlock(&lock);inside=previous;return id;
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

void modelos_strata_reference_stats(uint64_t *values)
{
    values[0]=mos_segment_reference_pages;
    values[1]=mos_segment_reference_bytes;
    values[2]=mos_segment_payload_bytes;
}
