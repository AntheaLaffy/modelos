/* SPDX-License-Identifier: MIT
 * Builder-only provenance across a production CUDA H2D call. libcuda may
 * copy pageable weights into its private pinned staging before publishing
 * GP_PUT. Preserve those observations as existing file references only after
 * comparing all 4096 bytes with the read-only model file. Unknown/partial
 * pages retain their original records; this never changes GPU computation.
 */
struct mos_transfer_page {uint64_t hash,offset;unsigned file;};
struct mos_transfer {
    struct mos_transfer *previous;
    struct mos_transfer_page *pages;
    size_t count;
    void *view;size_t length;unsigned file;uint64_t base;
};
static __thread struct mos_transfer *mos_transfer_current;
static int mos_transfer_compare(const void *a,const void *b)
{
    uint64_t x=((const struct mos_transfer_page *)a)->hash,y=((const struct mos_transfer_page *)b)->hash;
    return (x>y)-(x<y);
}
static struct mos_transfer *mos_transfer_begin(const void *pointer,size_t bytes,int kind)
{
    if(inside || kind!=1 || bytes<4096 || bytes>(1ULL<<30))return NULL;
    uintptr_t source=(uintptr_t)pointer;
    if(bytes>UINTPTR_MAX-source)return NULL;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    struct mos_transfer *t=calloc(1,sizeof(*t));if(!t)_exit(213);
    t->pages=calloc(2*(bytes/4096),sizeof(*t->pages));if(!t->pages)_exit(213);
    unsigned file=0;uint64_t offset=0;
    mos_gpu_file(source,bytes,&file,&offset);
    size_t shifts[2]={0,(-source)&4095ULL};
    for(unsigned alignment=0;alignment<2;alignment++){
        if(alignment && !shifts[alignment])continue;
        for(size_t at=shifts[alignment];at<=bytes-4096;at+=4096){
            unsigned f=file;uint64_t off=offset+at;
            if(!f && !mos_cpu_source(source+at,&f,&off))continue;
            uint64_t hash;
            if(!mos_gpu_file_hash(f,off,&hash,&t->view,&t->length,&t->file,&t->base))continue;
            const void *immutable=(const char *)t->view+off-t->base;
            if(memcmp((const char *)pointer+at,immutable,4096))continue;
            t->pages[t->count++]=(struct mos_transfer_page){hash,off,f};
        }
    }
    qsort(t->pages,t->count,sizeof(*t->pages),mos_transfer_compare);
    t->previous=mos_transfer_current;mos_transfer_current=t;
    pthread_mutex_unlock(&lock);inside=previous;return t;
}
static void mos_transfer_end(struct mos_transfer *t)
{
    if(!t)return;
    if(mos_transfer_current!=t)_exit(214);
    mos_transfer_current=t->previous;
    if(t->view)real_munmap(t->view,t->length);
    free(t->pages);free(t);
}
static int mos_staging_reference(const struct record *record,const void *data)
{
    struct mos_transfer *t=mos_transfer_current;
    if(!t || (record->kind!=8 && record->kind!=23) || record->size!=4096)return 0;
    uint64_t hash=image_hash(data,4096);size_t lo=0,hi=t->count;
    while(lo<hi){size_t mid=lo+(hi-lo)/2;if(t->pages[mid].hash<hash)lo=mid+1;else hi=mid;}
    for(size_t i=lo;i<t->count && t->pages[i].hash==hash;i++){
        struct mos_transfer_page *p=&t->pages[i];uint64_t checked;
        if(!mos_gpu_file_hash(p->file,p->offset,&checked,&t->view,&t->length,&t->file,&t->base) ||
           checked!=hash || memcmp(data,(const char *)t->view+p->offset-t->base,4096))continue;
        uint64_t reference[2]={p->offset,hash};
        struct record r=*record;r.kind=47;r.result=p->file;r.size=sizeof(reference);
        image_record(&r,reference);
        mos_staging_refs++;mos_staging_bytes+=4096;return 1;
    }
    return 0;
}
/* Qualification enters the same observation scope without a GPU or libcuda. */
void *modelos_strata_test_transfer_begin(const void *pointer,size_t bytes)
{ return mos_transfer_begin(pointer,bytes,1); }
void modelos_strata_test_transfer_page(uint64_t identity,uint64_t address,uint64_t offset,const void *data)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(23,next_seq(),address,identity,offset,0,0,data,4096);image_flush();
    pthread_mutex_unlock(&lock);inside=previous;
}
void modelos_strata_test_transfer_end(void *transfer){mos_transfer_end(transfer);}
