/* SPDX-License-Identifier: MIT */
/* Included by the fixed-role storage backend. NVMe Base 2.1, PCIe transport:
 * one owner, admin+I/O SQ/CQ, PRPs, phase-tag completion, no interrupts.
 * All device-visible RAM comes from the model-object DMA owner. No block
 * layer, namespace device, allocator, task or interrupt callback is involved. */
struct mos_nvme_command { u32 op, ns; u64 reserved, metadata, prp1, prp2; u32 cdw[6]; };
struct mos_nvme_completion { u32 result, reserved; u16 head, sq, cid, status; };
struct mos_nvme_queue {
 struct mos_nvme_command *sq;
 volatile struct mos_nvme_completion *cq;
 u64 sq_dma, cq_dma;
 u16 tail, head, cid, depth;
 u8 phase;
};
/* The SQ allocation is one page; its command size determines its capacity. */
enum { NV_IO_DEPTH = 4096 / sizeof(struct mos_nvme_command) };
struct mos_nvme_read {
 u64 cookie;
 void *destination;
 unsigned bytes,copy_shift;
 bool active,copy;
};
static struct {
 volatile u8 *bar;
 u32 bdf, stride, nsid, lba_shift, limit;
 u64 capacity, offset, timeout, identify_dma, prps_dma, bounce_dma;
 u8 *identify, *bounce;
 u64 *prps;
 struct mos_nvme_queue q[2];
 struct mos_nvme_read reads[NV_IO_DEPTH];
 unsigned active,peak,bounce_stride;
 bool enabled;
} nvme;
u64 mos_role_dma_alloc(u64,u64);
int mos_role_dma_free(u64);
static u32 nv_r32(unsigned reg) { return *(volatile u32 *)(nvme.bar+reg); }
static void nv_w32(unsigned reg,u32 value) { *(volatile u32 *)(nvme.bar+reg)=value; }
static void nv_w64(unsigned reg,u64 value) { nv_w32(reg,value);nv_w32(reg+4,value>>32); }
static int nv_ready(bool ready)
{
 u64 begin=role_tsc();
 while (!!(nv_r32(0x1c)&1)!=ready) {
  if((ready&&(nv_r32(0x1c)&2))||role_tsc()-begin>nvme.timeout)return -5;
  role_pause();
 }
 return 0;
}
/* Stop DMA before releasing any object, including on failed bring-up. */
static int role_nvme_reset(void)
{
 if(nvme.bar){nv_w32(0x14,0);if(nv_ready(false))return -5;}
 if(nvme.enabled)blk_pci_write(nvme.bdf,4,(blk_pci_read(nvme.bdf,4)&0xffff)&~4U);
 nvme.enabled=false;
 for(unsigned i=0;i<2;i++){
  if(nvme.q[i].sq_dma&&mos_role_dma_free(nvme.q[i].sq_dma))role_runtime_fault();
  if(nvme.q[i].cq_dma&&mos_role_dma_free(nvme.q[i].cq_dma))role_runtime_fault();
 }
 if(nvme.identify_dma&&mos_role_dma_free(nvme.identify_dma))role_runtime_fault();
 if(nvme.prps_dma&&mos_role_dma_free(nvme.prps_dma))role_runtime_fault();
 if(nvme.bounce_dma&&mos_role_dma_free(nvme.bounce_dma))role_runtime_fault();
 memset(&nvme,0,sizeof(nvme));return 0;
}
static int nv_alloc(u64 *physical,void **address,unsigned bytes)
{
 *physical=mos_role_dma_alloc(bytes,4096);if(!*physical)return -12;
 *address=role_va(*physical);memset(*address,0,bytes);return 0;
}
static int nv_queue(unsigned id,unsigned depth)
{
 struct mos_nvme_queue *q=&nvme.q[id];
 q->depth=depth;q->phase=1;
 if(nv_alloc(&q->sq_dma,(void **)&q->sq,4096)||
    nv_alloc(&q->cq_dma,(void **)&q->cq,4096))return -12;
 return 0;
}
static void nv_submit(unsigned id,struct mos_nvme_command *c,u16 cid)
{
 struct mos_nvme_queue *q=&nvme.q[id];
 c->op|=(u32)cid<<16;
 q->sq[q->tail]=*c;q->tail=(q->tail+1)%q->depth;
 __atomic_thread_fence(__ATOMIC_RELEASE);
 nv_w32(0x1000+2*id*nvme.stride,q->tail);
}
static int nv_poll(unsigned id)
{
 struct mos_nvme_queue *q=&nvme.q[id];
 volatile struct mos_nvme_completion *c=&q->cq[q->head];
 u16 status=__atomic_load_n(&c->status,__ATOMIC_ACQUIRE);
 if((status&1)!=q->phase)return 0;
 /* A foreign/stale completion is not a fence for our outstanding object. */
 if(c->cid!=q->cid||c->sq!=id||c->head>=q->depth)return -5;
 int rc=(status>>1)?-5:1;
 if(++q->head==q->depth){q->head=0;q->phase^=1;}
 __atomic_thread_fence(__ATOMIC_RELEASE);
 nv_w32(0x1000+(2*id+1)*nvme.stride,q->head);
 return rc;
}
static int nv_admin(struct mos_nvme_command *c)
{
 nv_submit(0,c,++nvme.q[0].cid);u64 begin=role_tsc();int rc;
 while(!(rc=nv_poll(0))){if(role_tsc()-begin>nvme.timeout)return -5;role_pause();}
 return rc<0?rc:0;
}
static int role_nvme_post(struct mos_strata_disk *d,u64 cookie,u64 source,void *destination,unsigned bytes)
{
 if(!role_ram_contains(role_pa(destination),bytes))return -22;
 struct mos_nvme_queue *q=&nvme.q[1];
 if(nvme.active>=q->depth-1)return -16;
 unsigned slot=0;while(slot<q->depth&&nvme.reads[slot].active)slot++;
 if(slot==q->depth)return -16;
 u64 start=source+nvme.offset*512;
 unsigned block=1U<<nvme.lba_shift,shift=start&(block-1);
 unsigned rounded=(shift+bytes+block-1)&~(block-1);
 if(rounded>nvme.limit)return -22;
 bool copy=shift||(bytes&(block-1))||(role_pa(destination)&3);
 u64 physical=copy?nvme.bounce_dma+(u64)slot*nvme.bounce_stride:role_pa(destination);
 struct mos_nvme_command c={.op=2,.ns=nvme.nsid,.prp1=physical};
 unsigned first=4096-(physical&4095),remaining=rounded>first?rounded-first:0;
 if(remaining){
  u64 next=(physical&~4095UL)+4096;
  if(remaining<=4096)c.prp2=next;
  else{
   unsigned count=(remaining+4095)/4096;
   if(count>4096/sizeof(u64))return -22;
   u64 *prps=(void *)((u8 *)nvme.prps+slot*4096);
   for(unsigned i=0;i<count;i++)prps[i]=next+4096UL*i;
   c.prp2=nvme.prps_dma+(u64)slot*4096;
  }
 }
 u64 lba=start>>nvme.lba_shift;
 c.cdw[0]=lba;c.cdw[1]=lba>>32;c.cdw[2]=(rounded>>nvme.lba_shift)-1;
 nvme.reads[slot]=(struct mos_nvme_read){.cookie=cookie,.destination=destination,
   .bytes=bytes,.copy_shift=shift,.active=true,.copy=copy};
 nvme.active++;if(nvme.peak<nvme.active)nvme.peak=nvme.active;
 nv_submit(1,&c,slot+1);return 0;
}
static int role_nvme_poll(struct mos_strata_disk *d,struct mos_strata_disk_completion *out)
{
 if(!nvme.active)return 0;
 struct mos_nvme_queue *q=&nvme.q[1];
 volatile struct mos_nvme_completion *c=&q->cq[q->head];
 u16 status=__atomic_load_n(&c->status,__ATOMIC_ACQUIRE);
 if((status&1)!=q->phase)return 0;
 u16 cid=c->cid;
 /* An unrecognized completion is not a fence: retain every destination. */
 if(!cid||cid>q->depth||!nvme.reads[cid-1].active||c->sq!=1||c->head>=q->depth)return -5;
 struct mos_nvme_read *r=&nvme.reads[cid-1];
 out->cookie=r->cookie;out->result=(status>>1)?-5:0;
 if(!out->result){
  if(r->copy)memcpy(r->destination,nvme.bounce+(u64)(cid-1)*nvme.bounce_stride+r->copy_shift,r->bytes);
  d->read_bytes+=r->bytes;d->read_requests++;
 }
 r->active=false;nvme.active--;
 if(++q->head==q->depth){q->head=0;q->phase^=1;}
 __atomic_thread_fence(__ATOMIC_RELEASE);
 nv_w32(0x1000+3*nvme.stride,q->head);return 1;
}
static u32 nv_crc(const u8 *data,unsigned bytes)
{
 u32 crc=~0U;
 while(bytes--){crc^=*data++;for(unsigned i=0;i<8;i++)crc=(crc>>1)^(0xedb88320U&-(crc&1));}
 return ~crc;
}
static u64 nv_u64(const u8 *p){u64 v;memcpy(&v,p,8);return v;}
/* The image may be a raw namespace or the unique typed partition in a GPT.
 * GPT is validated before any image-relative extent can be read. This port
 * uses 512-byte GPT logical blocks; raw 4KiB namespaces are also supported. */
static int nv_partition(struct mos_strata_disk *d)
{
 u8 *b=nvme.identify;
 int rc=mos_strata_disk_read(d,0,b,512);if(rc)return rc;
 if(!memcmp(b,"MOSGPU01",8))return 0;
 if(nvme.lba_shift!=9||b[510]!=0x55||b[511]!=0xaa)return -22;
 rc=mos_strata_disk_read(d,1,b,512);if(rc)return rc;
 u32 size,crc,count,entry_bytes,array_crc;
 memcpy(&size,b+12,4);memcpy(&crc,b+16,4);
 if(memcmp(b,"EFI PART",8)||size<92||size>512||nv_u64(b+24)!=1)return -22;
 memset(b+16,0,4);if(nv_crc(b,size)!=crc)return -22;
 u64 table=nv_u64(b+72),first=nv_u64(b+40),last=nv_u64(b+48);
 memcpy(&count,b+80,4);memcpy(&entry_bytes,b+84,4);memcpy(&array_crc,b+88,4);
 if(!count||count>128||entry_bytes!=128||first<34||first>last||last>=d->capacity||
    table<2||table>d->capacity||((count*128+511)/512)>d->capacity-table)return -22;
 rc=mos_strata_disk_read(d,table,nvme.bounce,(count*128+511)&~511U);if(rc)return rc;
 if(nv_crc(nvme.bounce,count*128)!=array_crc)return -22;
 const u8 type[16]={0xb5,0xd9,0xf9,0xc8,0x23,0x13,0x19,0x4b,0xa3,0xa8,0x4d,0x4f,0x53,0x49,0x4d,0x47};
 bool found=false;u64 start=0,end=0;
 for(unsigned i=0;i<count;i++){
  const u8 *e=nvme.bounce+i*128;
  if(!memcmp(e,type,16)){
   if(found)return -22;found=true;start=nv_u64(e+32);end=nv_u64(e+40);
   if(start<first||end>last||start>end)return -22;
  }
 }
 if(!found)return -19;
 nvme.offset=start;d->capacity=end-start+1;
 role_puts("STRATA_NVME GPT image_sector=");role_hex(start);role_puts("\n");return 0;
}
static int role_nvme_open(struct mos_strata_disk *d)
{
 u32 bdf;
 for(bdf=0;bdf<65536;bdf++)if((blk_pci_read(bdf,8)>>8)==0x010802)break;
 if(bdf==65536)return -19;
 memset(&nvme,0,sizeof(nvme));nvme.bdf=bdf;
 u32 low=blk_pci_read(bdf,16);
 if(low&1)return -22;
 u64 base=low&~15U;if((low&6)==4)base|=(u64)blk_pci_read(bdf,20)<<32;
 if(!base||base>=ROLE_DIRECT_LIMIT)return -22;
 blk_pci_write(bdf,4,(blk_pci_read(bdf,4)&0xffff)|0x406);nvme.enabled=true;
 nvme.bar=role_mmio_map(base,8192,false);if(!nvme.bar)return -22;
 u64 cap=nv_r32(0)|((u64)nv_r32(4)<<32);
 nvme.stride=4U<<((cap>>32)&15);
 nvme.timeout=role_tsc_hz*((cap>>24)&255)/2+role_tsc_hz;
 if(!(cap&(1ULL<<37))||((cap>>48)&15)||((cap&65535)+1)<2)return -22;
 nvme.bar=role_mmio_map(base,0x1000+4*nvme.stride,false);if(!nvme.bar)return -22;
 nv_w32(0x0c,~0U);nv_w32(0x14,0);if(nv_ready(false))return -5;
 unsigned depth=(cap&65535)+1;if(depth>NV_IO_DEPTH)depth=NV_IO_DEPTH;
 if(nv_queue(0,depth)||nv_queue(1,depth)||
    nv_alloc(&nvme.identify_dma,(void **)&nvme.identify,4096)||
    nv_alloc(&nvme.prps_dma,(void **)&nvme.prps,depth*4096))return -12;
 nv_w32(0x24,(depth-1)|((depth-1)<<16));nv_w64(0x28,nvme.q[0].sq_dma);nv_w64(0x30,nvme.q[0].cq_dma);
 nv_w32(0x14,1|(6<<16)|(4<<20));if(nv_ready(true))return -5;
 struct mos_nvme_command c={.op=6,.prp1=nvme.identify_dma,.cdw={1}};
 if(nv_admin(&c))return -5;
 unsigned mdts=nvme.identify[77];nvme.limit=ROLE_BLK_READ_MAX;
 if(mdts&&mdts<8&&nvme.limit>(4096U<<mdts))nvme.limit=4096U<<mdts;
 nvme.bounce_stride=nvme.limit+8192;
 if(nv_alloc(&nvme.bounce_dma,(void **)&nvme.bounce,depth*nvme.bounce_stride))return -12;
 c=(struct mos_nvme_command){.op=6,.prp1=nvme.identify_dma,.cdw={2}};
 if(nv_admin(&c))return -5;
 memcpy(&nvme.nsid,nvme.identify,4);if(!nvme.nsid||nvme.nsid==~0U)return -19;
 c=(struct mos_nvme_command){.op=6,.ns=nvme.nsid,.prp1=nvme.identify_dma};
 if(nv_admin(&c))return -5;
 u8 *id=nvme.identify;unsigned format=id[26]&15;
 u16 metadata;memcpy(&metadata,id+128+format*4,2);
 nvme.lba_shift=id[130+format*4];
 if(format>id[25]||metadata||(id[26]&0xf0)||id[29]||nvme.lba_shift<9||nvme.lba_shift>12)return -22;
 u64 blocks=nv_u64(id);if(!blocks||blocks>(~0UL>>(nvme.lba_shift-9)))return -22;
 nvme.capacity=blocks<<(nvme.lba_shift-9);
 if(nvme.capacity>~0UL/512)return -22;
 /* IEN=0 and contiguous queue memory. One queue pair is enough for this owner. */
 c=(struct mos_nvme_command){.op=5,.prp1=nvme.q[1].cq_dma,.cdw={1|((depth-1)<<16),1}};
 if(nv_admin(&c))return -5;
 c=(struct mos_nvme_command){.op=1,.prp1=nvme.q[1].sq_dma,.cdw={1|((depth-1)<<16),1|(1<<16)}};
 if(nv_admin(&c))return -5;
 d->nvme=true;d->open=true;d->capacity=nvme.capacity;d->read_limit=nvme.limit-4096;
 int rc=nv_partition(d);if(rc)return rc;
 role_puts("STRATA_NVME ready polled model-object-DMA irq=0 lba_shift=");role_hex(nvme.lba_shift);role_puts(" sectors=");role_hex(d->capacity);role_puts("\n");return 0;
}
