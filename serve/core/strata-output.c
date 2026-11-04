/* SPDX-License-Identifier: MIT
 * Builder-only output queue. Doorbells order observations, not filesystem
 * durability. Preserve every byte in a bounded ring and drain before footer
 * completion; only rejected/crashed captures may lose queued data.
 */
#include <time.h>
#define MOS_OUTPUT_BYTES (4U<<20)
#define MOS_OUTPUT_SLOTS 8
static struct {size_t used;int ready;unsigned char data[MOS_OUTPUT_BYTES];} mos_output[MOS_OUTPUT_SLOTS];
static pthread_mutex_t mos_output_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t mos_output_cond=PTHREAD_COND_INITIALIZER;
static pthread_once_t mos_output_once=PTHREAD_ONCE_INIT;
static pthread_t mos_output_thread;
static unsigned mos_output_head,mos_output_tail,mos_output_ready;
static int mos_output_started,mos_output_closing;
static uint64_t mos_output_bytes,mos_output_writes;
static uint64_t mos_now(void)
{
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;
}
static struct mos_timer mos_timer_begin(unsigned kind){return (struct mos_timer){kind,mos_now()};}
static void mos_timer_end(struct mos_timer *timer)
{
    __atomic_fetch_add(&mos_timing[timer->kind].calls,1,__ATOMIC_RELAXED);
    __atomic_fetch_add(&mos_timing[timer->kind].ns,mos_now()-timer->start,__ATOMIC_RELAXED);
}
static void mos_output_report(void)
{
    fprintf(stderr,"STRATA_CAPTURE_IO bytes=%llu writes=%llu queued=%u partial=%zu",
        (unsigned long long)mos_output_bytes,(unsigned long long)mos_output_writes,
        mos_output_ready,mos_output[mos_output_tail].used);
    const char *names[]={"ioctl","doorbell","segment","gpu_upload","host_index","fread"};
    for(unsigned i=0;i<6;i++)fprintf(stderr," %s_calls=%llu %s_ns=%llu",names[i],
        (unsigned long long)__atomic_load_n(&mos_timing[i].calls,__ATOMIC_RELAXED),names[i],
        (unsigned long long)__atomic_load_n(&mos_timing[i].ns,__ATOMIC_RELAXED));
    fputc('\n',stderr);mos_capture_progress();fflush(stderr);
}
static void mos_output_commit(void)
{
    if(!mos_output[mos_output_tail].used)return;
    mos_output[mos_output_tail].ready=1;mos_output_ready++;
    mos_output_tail=(mos_output_tail+1)%MOS_OUTPUT_SLOTS;
    pthread_cond_broadcast(&mos_output_cond);
}
static void *mos_output_worker(void *unused)
{
    (void)unused;inside=1;pthread_mutex_lock(&mos_output_lock);
    uint64_t reported=mos_now();
    for(;;){
        while(!mos_output_ready && !mos_output_closing){
            struct timespec until;clock_gettime(CLOCK_REALTIME,&until);until.tv_sec+=10;
            int status=pthread_cond_timedwait(&mos_output_cond,&mos_output_lock,&until);
            if(status==ETIMEDOUT){mos_output_commit();mos_output_report();}
        }
        if(!mos_output_ready && mos_output_closing)break;
        unsigned head=mos_output_head;size_t n=mos_output[head].used;
        pthread_mutex_unlock(&mos_output_lock);
        size_t done=0;uint64_t writes=0;
        while(done<n){
            ssize_t got=syscall(SYS_write,sink,mos_output[head].data+done,n-done);
            if(got<0 && errno==EINTR)continue;
            if(got<=0)_exit(210);
            done+=(size_t)got;writes++;
        }
        pthread_mutex_lock(&mos_output_lock);
        mos_output_bytes+=done;mos_output_writes+=writes;
        if(mos_now()-reported>=10000000000ULL){mos_output_report();reported=mos_now();}
        mos_output[head].used=0;mos_output[head].ready=0;
        mos_output_head=(head+1)%MOS_OUTPUT_SLOTS;mos_output_ready--;
        pthread_cond_broadcast(&mos_output_cond);
    }
    mos_output_report();pthread_mutex_unlock(&mos_output_lock);return NULL;
}
static void mos_output_start(void)
{
    if(pthread_create(&mos_output_thread,NULL,mos_output_worker,NULL))_exit(213);
    mos_output_started=1;
}
static void mos_output_append(const void *pointer,size_t bytes)
{
    pthread_once(&mos_output_once,mos_output_start);pthread_mutex_lock(&mos_output_lock);
    /* The footer closes observation. Later shared-library teardown is outside
     * the captured interval and cannot add records after it. */
    if(mos_output_closing){pthread_mutex_unlock(&mos_output_lock);return;}
    while(bytes){
        while(mos_output[mos_output_tail].ready)pthread_cond_wait(&mos_output_cond,&mos_output_lock);
        size_t at=mos_output[mos_output_tail].used;
        size_t n=bytes<MOS_OUTPUT_BYTES-at?bytes:MOS_OUTPUT_BYTES-at;
        memcpy(mos_output[mos_output_tail].data+at,pointer,n);
        pointer=(const char *)pointer+n;bytes-=n;mos_output[mos_output_tail].used+=n;
        if(mos_output[mos_output_tail].used==MOS_OUTPUT_BYTES)mos_output_commit();
    }
    pthread_mutex_unlock(&mos_output_lock);
}
static void mos_output_sync(void)
{
    if(!mos_output_started)return;
    pthread_mutex_lock(&mos_output_lock);
    while(mos_output[mos_output_tail].ready)pthread_cond_wait(&mos_output_cond,&mos_output_lock);
    mos_output_commit();
    while(mos_output_ready)pthread_cond_wait(&mos_output_cond,&mos_output_lock);
    pthread_mutex_unlock(&mos_output_lock);
}
static void mos_output_finish(void)
{
    if(!mos_output_started)return;
    mos_output_sync();pthread_mutex_lock(&mos_output_lock);mos_output_closing=1;
    pthread_cond_broadcast(&mos_output_cond);pthread_mutex_unlock(&mos_output_lock);
    pthread_join(mos_output_thread,NULL);
}
