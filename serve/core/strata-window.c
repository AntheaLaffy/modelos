/* SPDX-License-Identifier: MIT
 * One graph-uploaded solo window, with fixed CPU-produced PLE inputs.
 * No weight/bank shadow; full checkpoints reuse the segmented journal.
 */
static uintptr_t mos_window_owner;
static unsigned mos_window_active,mos_window_step;
static uintptr_t mos_initial_owner;
int modelos_strata_initial_select(void *owner,int64_t position)
{
    const char *enabled=getenv("MODELOS_STRATA_CAPTURE_MODEL_INITIAL");
    if(!enabled || strcmp(enabled,"1") || position!=0)return 0;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    int selected=!mos_initial_owner;
    if(selected)mos_initial_owner=(uintptr_t)owner;
    pthread_mutex_unlock(&lock);inside=previous;return selected;
}
void modelos_strata_initial_boundary(void *owner)
{
    if((uintptr_t)owner!=mos_initial_owner)_exit(224);
    modelos_strata_publish_cpu();
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(58,next_seq(),(uintptr_t)owner,0,0,0,0,NULL,0);
    image_flush();pthread_mutex_unlock(&lock);inside=previous;
    l1_checkpoint("strata-model-initial");
}
int modelos_strata_window_select(void *owner,int tokens,int64_t position)
{
    const char *enabled=getenv("MODELOS_STRATA_CAPTURE_WINDOW");
    if(!enabled || strcmp(enabled,"1"))return 0;
    const char *target=getenv("MODELOS_STRATA_WINDOW_TARGET");
    if(target && !strcmp(target,"decode") && (tokens!=1 || position<=0))return 0;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    int selected=!mos_window_owner;
    if(selected)mos_window_owner=(uintptr_t)owner;
    pthread_mutex_unlock(&lock);inside=previous;return selected;
}
void modelos_strata_window_context(void *owner,const uint64_t *info,size_t count)
{
    if((uintptr_t)owner!=mos_window_owner || count!=16 || info[0]!=1)_exit(223);
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    event(56,next_seq(),(uintptr_t)owner,count,0,0,0,info,count*8);
    pthread_mutex_unlock(&lock);inside=previous;
}
void modelos_strata_window_boundary(unsigned phase,void *owner,void *graph,
                                    const uint64_t *info,size_t count)
{
    if((uintptr_t)owner!=mos_window_owner || phase>1 || count!=28 || info[0]!=1)_exit(221);
    modelos_strata_publish_cpu();
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    if(!phase){mos_window_active=1;mos_window_step=0;}else mos_window_active=0;
    event(54,next_seq(),(uintptr_t)owner,(uintptr_t)graph,phase,0,0,info,count*8);
    image_flush();pthread_mutex_unlock(&lock);inside=previous;
    fprintf(stderr,"STRATA_WINDOW_CHECKPOINT phase=%u begin=1\n",phase);
    l1_checkpoint(phase?"strata-window-after":"strata-window-before");
    fprintf(stderr,"STRATA_WINDOW_CHECKPOINT phase=%u complete=1 steps=%u\n",phase,mos_window_step);
}
void modelos_strata_plan_binding(int64_t layer,int64_t tokens,int64_t top,
                                 const uint64_t *info,size_t count)
{
    if(count!=20)_exit(222);
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    if(mos_window_active && info[16]==mos_window_owner)
        event(55,next_seq(),layer,tokens,top,mos_window_step++,0,info,count*8);
    pthread_mutex_unlock(&lock);inside=previous;
}
