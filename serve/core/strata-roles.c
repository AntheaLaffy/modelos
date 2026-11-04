/* SPDX-License-Identifier: MIT
 * Named production buffers distinguish CPU publication from device stores
 * through mapped host aliases. No GPU-written value is substituted for live
 * computation. Full snapshots still record actual bytes. Mask only the exact
 * declared device-output bytes when validating CPU source-write coverage;
 * neighboring CPU bytes on the same page retain their strict hash gate.
 */
#define MOS_ROLES 8192
static struct {uintptr_t address;size_t bytes;unsigned role;char name[80];} mos_roles[MOS_ROLES];
static unsigned mos_roles_count;
static void mos_role_dirty(uintptr_t address,size_t bytes,int device)
{
    for(unsigned id=1;id<8193;id++){
        struct mos_host_segment *s=&mos_segments[id];
        if(!s->bytes || address>=s->address+s->bytes || s->address>=address+bytes)continue;
        size_t first=(address>s->address?address-s->address:0)/4096;
        size_t last=((address+bytes<s->address+s->bytes?address+bytes-s->address:s->bytes)+4095)/4096;
        for(size_t p=first;p<last;p++){
            if(device)s->device_roles[p]=1;
            s->file[p]=0;s->gpu_output[p]=0;
            if(!s->dirty[p]){s->dirty[p]=1;s->queue[s->pending++]=(uint32_t)p;}
        }
    }
}
void modelos_strata_host_role(void *pointer,size_t bytes,unsigned role,const char *name)
{
    uintptr_t address=(uintptr_t)pointer;
    if(!address || !bytes || bytes>UINTPTR_MAX-address || !role || role>3 || strlen(name)>=80)_exit(217);
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    unsigned slot=MOS_ROLES;
    for(unsigned i=0;i<mos_roles_count;i++){
        if(mos_roles[i].role && mos_roles[i].address==address){slot=i;break;}
        if(!mos_roles[i].role && slot==MOS_ROLES)slot=i;
    }
    if(slot==MOS_ROLES){if(mos_roles_count==MOS_ROLES)_exit(217);slot=mos_roles_count++;}
    mos_roles[slot].address=address;mos_roles[slot].bytes=bytes;mos_roles[slot].role=role;
    strcpy(mos_roles[slot].name,name);mos_role_dirty(address,bytes,role&2);
    event(49,next_seq(),address,bytes,role,0,0,name,strlen(name));
    pthread_mutex_unlock(&lock);inside=previous;
}
void modelos_strata_publish_cpu(void)
{
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    for(unsigned i=0;i<mos_roles_count;i++)if(mos_roles[i].role&1)
        mos_role_dirty(mos_roles[i].address,mos_roles[i].bytes,0);
    pthread_mutex_unlock(&lock);inside=previous;
}
static void mos_role_retire(void *pointer)
{
    for(unsigned i=0;i<mos_roles_count;i++)if(mos_roles[i].role && mos_roles[i].address==(uintptr_t)pointer){
        mos_role_dirty(mos_roles[i].address,mos_roles[i].bytes,0);mos_roles[i].role=0;
    }
}
static uint64_t mos_role_cpu_hash(uint64_t id,size_t page,const unsigned char *data,unsigned bytes,uint64_t hash)
{
    struct mos_host_segment *s=&mos_segments[id];if(!s->device_roles[page])return hash;
    unsigned char cpu[4096];memcpy(cpu,data,bytes);uintptr_t first=s->address+page*4096,last=first+bytes;
    for(unsigned i=0;i<mos_roles_count;i++)if(mos_roles[i].role&2){
        uintptr_t lo=mos_roles[i].address,hi=lo+mos_roles[i].bytes;
        if(lo>=last || hi<=first)continue;
        if(lo<first)lo=first;if(hi>last)hi=last;
        memset(cpu+lo-first,0,hi-lo);
    }
    return image_hash(cpu,bytes);
}
