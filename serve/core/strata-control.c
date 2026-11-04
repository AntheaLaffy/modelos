/* libcuda 615.78.08's 0x2080a026 marshaler uses a 0x214-byte envelope:
 * u32 at 0, u8 at 4, u32 at 8/12/16 and up to 32 inline 16-byte entries at 20.
 * The builder checks the size, scalar header, count bound, stride and copies.
 * Header padding and inactive tail stay verbatim in buffer() records. Inspect
 * only active entries for unresolved pointer candidates; never suppress one.
 */
static int mos_control_inline_known(unsigned kind,uint64_t seq,unsigned cmd,const void *arg,size_t bytes)
{
    uint32_t count;
    if(cmd!=0x2080a026 || bytes!=0x214)return 0;
    memcpy(&count,(const char *)arg+16,sizeof(count));
    if(count>32)return 0;
    for(size_t at=20;at+8<=20+16*count;at+=4){
        uint64_t candidate;memcpy(&candidate,(const char *)arg+at,8);
        if(candidate>=0x700000000000ULL && candidate<0x800000000000ULL){
            if(kind==11){
                if(mos_control_pending_count==64){event(9,seq,candidate,cmd,0x2000+at,-1,ENOSPC,NULL,0);continue;}
                mos_control_pending[mos_control_pending_count++]=(struct mos_control_candidate){candidate,cmd,0x2000+at};
            }else event(9,seq,candidate,cmd,0x2000+at,-1,ENOTSUP,NULL,0);
        }
    }
    return 1;
}

/* SPDX-License-Identifier: MIT
 * Unknown RM control pointer candidates are provisional until return status.
 * Failed controls retain their inline input/output and status, but cannot be
 * rejected as missing successful state on the basis of pointer-looking padding.
 * Successful controls still reject every unknown input or output candidate.
 */
static void mos_control_result(uint64_t seq,unsigned cmd,void *arg,size_t bytes,int result)
{
    if(cmd!=NV_ESC_RM_CONTROL || bytes!=sizeof(NVOS54_PARAMETERS)){
        if(mos_control_pending_count)_exit(220);
        return;
    }
    const NVOS54_PARAMETERS *p=arg;
    if(mos_control_pending_count){
        unsigned n=p->paramsSize<64?p->paramsSize:64;
        char hex[129];const unsigned char *data=(const void *)(uintptr_t)p->params;
        static const char digits[]="0123456789abcdef";
        for(unsigned i=0;i<n;i++){hex[2*i]=digits[data[i]>>4];hex[2*i+1]=digits[data[i]&15];}
        hex[2*n]=0;
        fprintf(stderr,"STRATA_CAPTURE_CONTROL_SCHEMA seq=%llu cmd=%x ioctl=%d status=%x size=%u candidates=%u inline=%s\n",
            (unsigned long long)seq,p->cmd,result,p->status,p->paramsSize,mos_control_pending_count,hex);
    }
    if(result==0 && p->status==NV_OK){
        for(unsigned i=0;i<mos_control_pending_count;i++){
            const struct mos_control_candidate *c=&mos_control_pending[i];
            event(9,seq,c->address,c->command,c->field,-1,ENOTSUP,NULL,0);
        }
    }else if(mos_control_pending_count){
        event(51,seq,p->cmd,p->status,mos_control_pending_count,result,0,NULL,0);
    }
    mos_control_pending_count=0;
}

/* CPU-only milestone: real parser, failed call versus successful unknown
 * pointers. It never executes an ioctl or submits GPU work. */
uint64_t modelos_strata_test_control_result(unsigned status)
{
    uint64_t fields[2]={0x7f0000000400ULL,0x7fde00000000ULL};
    NVOS54_PARAMETERS p={0};
    p.cmd=0x2080ffff;p.params=(NvP64)(uintptr_t)fields;
    p.paramsSize=sizeof(fields);p.status=status;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    uint64_t before=mos_record_count[9],seq=next_seq();
    mos_control_pending_count=0;
    nested(11,seq,NV_ESC_RM_CONTROL,&p,sizeof(p));
    mos_control_result(seq,NV_ESC_RM_CONTROL,&p,sizeof(p),0);
    nested(12,seq,NV_ESC_RM_CONTROL,&p,sizeof(p));
    image_flush();
    uint64_t difference=mos_record_count[9]-before;
    pthread_mutex_unlock(&lock);inside=previous;return difference;
}

uint64_t modelos_strata_test_control_inline(unsigned pointer_entry)
{
    unsigned char bytes[0x214]={0};
    const uint64_t padding[2]={0x7f0000000400ULL,0x7fde00000000ULL};
    memcpy(bytes,padding,sizeof(padding));
    const uint32_t count=2;memcpy(bytes+16,&count,4);
    const uint64_t entries[4]={1,2407000,16,14001000};
    memcpy(bytes+20,entries,sizeof(entries));
    if(pointer_entry)memcpy(bytes+28,padding+1,8);
    /* The marshaler does not consume the rest of this malloc buffer. */
    memcpy(bytes+64,padding,sizeof(padding));
    NVOS54_PARAMETERS p={0};p.cmd=0x2080a026;p.params=(NvP64)(uintptr_t)bytes;
    p.paramsSize=sizeof(bytes);p.status=NV_OK;
    int previous=inside;inside=1;pthread_mutex_lock(&lock);
    uint64_t before=mos_record_count[9],seq=next_seq();
    mos_control_pending_count=0;
    nested(11,seq,NV_ESC_RM_CONTROL,&p,sizeof(p));
    mos_control_result(seq,NV_ESC_RM_CONTROL,&p,sizeof(p),0);
    nested(12,seq,NV_ESC_RM_CONTROL,&p,sizeof(p));image_flush();
    uint64_t difference=mos_record_count[9]-before;
    pthread_mutex_unlock(&lock);inside=previous;return difference;
}
