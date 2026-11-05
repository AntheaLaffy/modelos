/* SPDX-License-Identifier: MIT
 * Bounded source observation of production MTP prefill and draft transactions.
 * No inferred buffer ownership, model-bank scan or compute substitution.
 */
static uintptr_t mos_mtp_owner;
static unsigned mos_mtp_selected[2],mos_mtp_active;
int modelos_strata_mtp_select(void *owner,unsigned kind,unsigned rows)
{
 const char *target=getenv("MODELOS_STRATA_WINDOW_TARGET");
 if(!target || strcmp(target,"mtp") || kind>1 || rows<1 || rows>8)return 0;
 int previous=inside;inside=1;pthread_mutex_lock(&lock);
 int selected=!(mos_mtp_selected[kind]&(1U<<rows)) && (!mos_mtp_owner || mos_mtp_owner==(uintptr_t)owner);
 if(selected){mos_mtp_owner=(uintptr_t)owner;mos_mtp_selected[kind]|=1U<<rows;}
 pthread_mutex_unlock(&lock);inside=previous;return selected;
}
void modelos_strata_mtp_boundary(unsigned phase,void *owner,void *graph,const uint64_t *info,size_t count)
{
 if(phase>1 || count!=40 || info[0]!=1 || info[1]>1 || (uintptr_t)owner!=mos_mtp_owner)_exit(227);
 if((!phase && mos_mtp_active) || (phase && !mos_mtp_active))_exit(228);
 modelos_strata_publish_cpu();
 int previous=inside;inside=1;pthread_mutex_lock(&lock);
 event(60,next_seq(),(uintptr_t)owner,(uintptr_t)graph,phase,0,0,info,count*8);
 mos_mtp_active=!phase;image_flush();pthread_mutex_unlock(&lock);inside=previous;
 l1_checkpoint(info[1]?(phase?"strata-mtp-draft-after":"strata-mtp-draft-before"):
                          (phase?"strata-mtp-prefill-after":"strata-mtp-prefill-before"));
}
