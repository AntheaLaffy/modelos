"""Adapt the existing ioctl/mmap recorder for a full production Python process."""
from pathlib import Path


def source(repo, output):
    text = (repo / 'serve/gpu-l1/recorder.c').read_text()
    # Retain the existing typed ioctl buffers and real CPU store traps.
    text = text.replace('maps[512]', 'maps[8192]').replace('i<512', 'i<8192').replace('i==512', 'i==8192')
    # A bounded ring limits outstanding stores, not the lifetime of a whole
    # production process. Completed records already emitted under lock may be
    # reused; a per-slot generation prevents stale completion on wraparound.
    # Keep the original 240-byte payload, including completed == 1, so existing
    # instruction decoding and old recordings retain exactly the same ABI.
    needle = 'static struct store stores[8192];'
    assert needle in text
    text = text.replace(needle, '''#define IMAGE_STORE_CAPACITY 524288U
static struct store stores[IMAGE_STORE_CAPACITY];
static unsigned image_store_ready[IMAGE_STORE_CAPACITY];
static __thread unsigned image_store_ticket;''')
    needle = '''            if(slot>=8192) _exit(121);
            struct store *s=&stores[slot];'''
    assert needle in text
    text = text.replace(needle, '''            if(slot==~0U || slot-__atomic_load_n(&stores_flushed,__ATOMIC_ACQUIRE)>=IMAGE_STORE_CAPACITY) _exit(121);
            struct store *s=&stores[slot%IMAGE_STORE_CAPACITY];
            image_store_ticket=slot+1;''')
    needle = '__atomic_store_n(&stepping->completed,1,__ATOMIC_RELEASE);stepping=NULL;return;'
    assert needle in text
    text = text.replace(needle, '''__atomic_store_n(&stepping->completed,1,__ATOMIC_RELEASE);
        __atomic_store_n(&image_store_ready[(image_store_ticket-1)%IMAGE_STORE_CAPACITY],image_store_ticket,__ATOMIC_RELEASE);
        stepping=NULL;return;''')
    needle = '''    while(stores_flushed<count && stores_flushed<8192) {
        struct store *s=&stores[stores_flushed];'''
    assert needle in text
    text = text.replace(needle, '''    while(stores_flushed<count) {
        unsigned slot=stores_flushed%IMAGE_STORE_CAPACITY;
        if(__atomic_load_n(&image_store_ready[slot],__ATOMIC_ACQUIRE)!=stores_flushed+1)break;
        struct store *s=&stores[slot];''')
    text = text.replace('        stores_flushed++;', '        __atomic_add_fetch(&stores_flushed,1,__ATOMIC_RELEASE);')
    text = text.replace(' || m->size>64*1024*1024', '')
    needle = '    if (path) sink = syscall(SYS_openat,AT_FDCWD,path,O_WRONLY|O_CLOEXEC,0);'
    assert needle in text
    text = text.replace(needle, '''    char process_path[4096];
    const char *directory=getenv("MODELOS_IMAGE_CAPTURE");
    if(directory){snprintf(process_path,sizeof(process_path),"%s/events-%d.bin",directory,getpid());path=process_path;}
    if(path) sink=syscall(SYS_openat,AT_FDCWD,path,O_WRONLY|O_CLOEXEC|O_CREAT|O_TRUNC,0600);
''')
    # Record zero pages without 4096 identical zero bytes; no range is truncated.
    needle = 'event(8,seq,(uintptr_t)m->p+offset,m->id,offset,0,0,page,n);changed++;'
    assert needle in text
    text = text.replace(needle, '''unsigned nonzero=0;for(unsigned j=0;j<n;j++)nonzero|=page[j];
                    if(nonzero)event(8,seq,(uintptr_t)m->p+offset,m->id,offset,0,0,page,n);
                    else event(19,seq,(uintptr_t)m->p+offset,m->id,offset,n,0,NULL,0);
                    changed++;''')
    text = text.replace('static void flush_stores(void);', 'static void flush_stores(void);\nstatic void image_record(const struct record *,const void *);\nstatic void image_flush(void);\nstatic void image_dma_checkpoint(uint64_t);\nstatic uint64_t image_dma_bytes[8193];\nstatic uint64_t image_hash(const unsigned char *,unsigned);\nstatic int image_sigaction_real(int,const struct sigaction *,struct sigaction *);\nstatic void image_check_handlers(uint64_t);\nstatic void image_observe_ioctl(int,unsigned long,unsigned,void *,size_t,int);\nstatic void image_map_allocations(uint64_t);\nstatic void image_observe_mmap(int,uint64_t,void *,size_t);\nstatic void image_before_doorbell(void);\nstatic int image_is_userd(uint64_t,uint64_t);\nstatic void image_before_submission(uint64_t,uint64_t);')
    text = text.replace('    write_all(&r, sizeof(r)); if (size) write_all(data, size);', '    image_record(&r,data);')
    text = text.replace('    nested(12,seq,cmd,payload,payload_size);', '    nested(12,seq,cmd,payload,payload_size);\n    image_observe_ioctl(fd,request,cmd,payload,payload_size,result);')
    # The same live CUDA graphs can become the Linux control after capture.
    # Detachment restores original protections and bypasses all observation.
    text = text.replace('static int sink = -1;', 'static int sink = -1;\nstatic volatile sig_atomic_t image_detached;')
    text = text.replace('if (inside || !is_nv(fd))', 'if (inside || image_detached || !is_nv(fd))')
    text = text.replace('if(!inside){inside=1;mapped(', 'if(!inside && !image_detached){inside=1;mapped(')
    text = text.replace('    if(!inside) {', '    if(!inside && !image_detached) {')
    text = text.replace('static void flush_stores(void);', 'static int image_host_write_fault(uint64_t);\nstatic void flush_stores(void);')
    text = text.replace('        uintptr_t address=(uintptr_t)info->si_addr;', '        uintptr_t address=(uintptr_t)info->si_addr;\n        if(image_host_write_fault(address))return;')
    text = text.replace('    event(2,seq,fd,request,(uintptr_t)arg,result,error,NULL,0);', '    image_check_handlers(seq);\n    event(2,seq,fd,request,(uintptr_t)arg,result,error,NULL,0);')
    text = text.replace('    install_handlers();\n    for(unsigned i=0;i<8192;', '    install_handlers();\n    image_map_allocations(seq);\n    image_dma_checkpoint(seq);\n    for(unsigned i=0;i<8192;')
    # A fresh Linux control needs live graph handles and ordinary CPU aliases,
    # not another GPU-memory snapshot of an already frozen native image.
    text = text.replace('    image_dma_checkpoint(seq);', '''    if(getenv("MODELOS_IMAGE_METADATA_ONLY")) {
        if(!strcmp(getenv("MODELOS_IMAGE_METADATA_ONLY"),"dma"))image_dma_checkpoint(seq);
        event(27,seq,0,0,0,0,0,label,strlen(label));image_flush();
        pthread_mutex_unlock(&lock);inside=0;return;
    }
    image_dma_checkpoint(seq);''')

    text = text.replace('for(size_t offset=0;offset<m->size;offset+=4096)', 'for(size_t offset=m->id<8193?image_dma_bytes[m->id]:0;offset<m->size;offset+=4096)')
    # Builder-only staging uses the existing fault-checked memcpy in parallel
    # for fallback BAR ranges. Keep the exact legacy page/hash/error records;
    # never omit a range merely because CUDA cannot DMA-read it.
    text = text.replace('static void image_dma_checkpoint(uint64_t);', 'static void image_dma_checkpoint(uint64_t);\nstatic int image_bar_stage(const void *,size_t);\nstatic unsigned char *image_bar_staging;')
    text = text.replace('static int image_bar_stage(const void *,size_t);', 'static int image_bar_stage(const void *,size_t);\nstatic uint64_t image_time_ns(void);\nstatic uint64_t image_io_ns,image_dma_copy_ns,image_dma_scan_ns;')
    text = text.replace('    uint64_t seq=next_seq();\n    event(7,seq,', '    uint64_t seq=next_seq();\n    uint64_t ck_begin=image_time_ns(),ck_io=image_io_ns,ck_copy=image_dma_copy_ns,ck_scan=image_dma_scan_ns;\n    event(7,seq,')
    text = text.replace('    image_map_allocations(seq);\n    if(getenv', '    image_map_allocations(seq);\n    uint64_t ck_map=image_time_ns();\n    if(getenv')
    text = text.replace('    image_dma_checkpoint(seq);\n    for(unsigned i=', '    image_dma_checkpoint(seq);\n    uint64_t ck_dma=image_time_ns();\n    for(unsigned i=')
    text = text.replace('        unsigned changed=0;\n        for(size_t offset=', '        unsigned changed=0;size_t staged_begin=0,staged_end=0;\n        for(size_t offset=')
    needle = '            int sig=probe_page(page,(char *)m->p+offset,n);'
    assert needle in text
    text = text.replace(needle, '''            if(getenv("MODELOS_IMAGE_BAR_READERS") && m->size>=8*1024*1024 && offset>=staged_end){
                size_t count=m->size-offset<64*1024*1024?m->size-offset:64*1024*1024;
                staged_begin=offset;staged_end=offset+count;
                if(image_bar_stage((char *)m->p+offset,count))staged_begin=staged_end;
            }
            int sig;
            if(offset>=staged_begin && offset+n<=staged_end){memcpy(page,image_bar_staging+offset-staged_begin,n);sig=0;}
            else sig=probe_page(page,(char *)m->p+offset,n);''')
    text = text.replace('        if(prot==PROT_WRITE) {', '        image_observe_mmap(fd,id,p,n);\n        if(prot==PROT_WRITE) {')
    text = text.replace('maps[i].prot==PROT_WRITE &&', '(maps[i].prot==PROT_WRITE || image_is_userd(address,maps[i].id)) &&')
    text = text.replace('            unsigned slot=__atomic_fetch_add', '            image_before_submission(address,maps[i].id);\n            unsigned slot=__atomic_fetch_add')
    text = text.replace('    pthread_mutex_unlock(&lock);inside=0;\n}\n\n__attribute__((destructor))', '    event(27,seq,0,0,0,0,0,label,strlen(label));\n    image_flush();\n    pthread_mutex_unlock(&lock);inside=0;\n}\n\n__attribute__((destructor))')
    text = text.replace('    image_flush();\n    pthread_mutex_unlock(&lock);inside=0;\n}\n\n__attribute__((destructor))', '''    image_flush();
    uint64_t ck_end=image_time_ns();
    if(ck_end)fprintf(stderr,"IMAGE_CHECKPOINT %s map_ns=%llu dma_ns=%llu bar_scan_ns=%llu cuda_copy_ns=%llu dma_scan_emit_ns=%llu io_ns=%llu total_ns=%llu\\n",label,
        (unsigned long long)(ck_map-ck_begin),(unsigned long long)(ck_dma-ck_map),(unsigned long long)(ck_end-ck_dma),
        (unsigned long long)(image_dma_copy_ns-ck_copy),(unsigned long long)(image_dma_scan_ns-ck_scan),
        (unsigned long long)(image_io_ns-ck_io),(unsigned long long)(ck_end-ck_begin));
    pthread_mutex_unlock(&lock);inside=0;
}

__attribute__((destructor))''')
    text = text.replace('event(16,next_seq(),store_count,stores_flushed,0,0,0,NULL,0);', 'event(16,next_seq(),store_count,stores_flushed,0,0,0,NULL,0);image_flush();')
    text = text.replace('sigaction(sig,old,NULL);raise(sig)', 'image_sigaction_real(sig,old,NULL);raise(sig)')
    text = text.replace('sigaction(sig,&saved_trap,NULL);raise(sig)', 'image_sigaction_real(sig,&saved_trap,NULL);raise(sig)')
    text = text.replace('if(m->hashes)for(unsigned j=0;j<n;j++)hash=(hash^page[j])*1099511628211ULL;', 'if(m->hashes)hash=image_hash(page,n);')
    text += '\n' + (repo / 'serve/kernels/image-recorder.c').read_text()
    output.write_text(text)
