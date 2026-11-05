// SPDX-License-Identifier: GPL-2.0-only
/* RM-free diagnostic prefix. No NVIDIA headers, objects or RM symbols.
 * Register meanings/framing follow NVIDIA MIT sources at the producer pin:
 * timer_gh100.c, message_queue_cpu.c, msgq.c and mctp_format.h.
 * The emitted first event must be read from fresh DMA memory, never the tape.
 */
#include <linux/pci.h>
#include <linux/init.h>
#include <linux/delay.h>
#include <linux/ktime.h>
#include <linux/modelos_m3.h>
#include <linux/unaligned.h>
#include <asm/io.h>
extern const u8 m3_boot_begin[],m3_boot_end[];
struct operation {u32 kind,bytes;u64 address,value;} __packed;
static void __iomem *bar;
static u64 queue_pa;
static bool arena(u64 a,u64 n)
{
 return (a>=M3_LOW_BASE&&a-M3_LOW_BASE<=M3_LOW_SIZE&&n<=M3_LOW_SIZE-(a-M3_LOW_BASE))||
        (a>=M3_HIGH_BASE&&a-M3_HIGH_BASE<=M3_HIGH_SIZE&&n<=M3_HIGH_SIZE-(a-M3_HIGH_BASE));
}
static int poll32(u32 off,u32 want,u64 index)
{
 u64 deadline=ktime_get_ns()+3ULL*NSEC_PER_SEC;u32 got;
 do {got=readl(bar+off);if(got==want)return 0;usleep_range(20,40);}while(ktime_get_ns()<deadline);
 pr_err("M3_BOOT_POLL_FAIL op=%llu offset=%x want=%x got=%x\n",index,off,want,got);return -ETIMEDOUT;
}
static void timer(void)
{
 u32 hi,lo,hi2;u64 offset;
 do {hi=readl(bar+0x118f58);lo=readl(bar+0x118f54);hi2=readl(bar+0x118f58);}while(hi!=hi2);
 offset=ktime_get_real_ns()-(((u64)hi<<32)|lo);
 writel(offset>>32,bar+0x118df8);writel((u32)offset|1,bar+0x118df4);
}
static int send_gmc(u32 type,const u8 *d,u32 n)
{
 u8 *q;u32 words[6]={0x4d435450,n+24,0xc0000001,(type<<24)|0x10de7e,n,0};
 if(!queue_pa||n+24>4096)return -EINVAL;
 /* First host message: tx cursor starts at zero, entries follow 4KiB hdr.
  * Head is advanced by the next ordered MMIO write, after this release fence.
  */
 q=__va(queue_pa+0x2000);memset(q,0,4096);memcpy(q,words,sizeof(words));memcpy(q+24,d,n);wmb();
 pr_info("M3_BOOT_GMC_STAGED bytes=%u queue=%llx rm_linked=0\n",n,queue_pa);return 0;
}
static int receive(const u8 *expected,u32 n)
{
 const u8 *q;u32 magic,total,wire_n,head;u64 deadline=ktime_get_ns()+3ULL*NSEC_PER_SEC;
 /* The producer's first consume write has already moved tail to 1. Read
  * first event slot, whose source is GSP DMA in this fresh boot. */
 do {head=readl(bar+0x110c80);if(head)break;usleep_range(20,40);}while(ktime_get_ns()<deadline);
 dma_rmb();q=__va(queue_pa+0x42000);magic=get_unaligned_le32(q);total=get_unaligned_le32(q+4);wire_n=get_unaligned_le32(q+16);
 pr_info("M3_BOOT_EVENT head=%u magic=%x total=%u bytes=%u function=%x expected=%x rm_linked=0\n",head,magic,total,wire_n,get_unaligned_le32(q+36),get_unaligned_le32(expected+12));
 if(!head||magic!=0x4d435450||wire_n!=n||total!=n+24||memcmp(q+24,expected,n))return -EIO;
 pr_info("M3_BOOT_FIRST_EVENT_PASS bytes=%u rm_linked=0 cubin_checked=0\n",n);return 0;
}
static int __init boot(void)
{
 struct pci_dev *gpu=NULL;const u8 *p=m3_boot_begin;u64 index=0;int rc=-ENODEV;
 for_each_pci_dev(gpu)if(gpu->vendor==0x10de&&gpu->device==0x2b85)break;
 if(!gpu)goto out;
 rc=pci_enable_device_mem(gpu);if(rc)goto out;
 pci_set_master(gpu);rc=dma_set_mask_and_coherent(&gpu->dev,DMA_BIT_MASK(64));if(rc)goto out;
 bar=pci_iomap(gpu,0,0);if(!bar){rc=-ENOMEM;goto out;}
 pr_info("M3_BOOT_BEGIN pci=%s bar0=%llx bytes=%llu rm_linked=0\n",pci_name(gpu),(u64)pci_resource_start(gpu,0),(u64)(m3_boot_end-m3_boot_begin));
 while(p<m3_boot_end){
  struct operation op;
  if(m3_boot_end-p<sizeof(op)){rc=-EINVAL;break;}
  memcpy(&op,p,sizeof(op));p+=sizeof(op);index++;
  if(op.bytes>m3_boot_end-p){rc=-EINVAL;break;}
  if(!op.kind){rc=0;break;}
  if((op.kind==1||op.kind==2)&&(op.address&3||op.address+4>pci_resource_len(gpu,0))){rc=-EINVAL;break;}
  if(op.kind==1){wmb();writel(op.value,bar+op.address);}
  else if(op.kind==2){rc=poll32(op.address,op.value,index);if(rc)break;}
  else if(op.kind==3){
   if(!arena(op.address,op.bytes)){rc=-EINVAL;break;}
   memcpy(__va(op.address),p,op.bytes);wmb();
   /* The shared ring is the only 528384-byte initial RAM write. */
   if(op.bytes==528384)queue_pa=op.address;
  }
  else if(op.kind==4){rc=send_gmc(op.address,p,op.bytes);if(rc)break;}
  else if(op.kind==5){rc=receive(p,op.bytes);if(rc)break;}
  else if(op.kind==6)timer();
  else if(op.kind==7){u32 got=readl(bar+op.address);if(got!=op.value){pr_err("M3_BOOT_PORT_FAIL op=%llu offset=%llx want=%llx got=%x\n",index,op.address,op.value,got);rc=-EIO;break;}}
  else {rc=-EINVAL;break;}
  p+=op.bytes;
 }
out:
 pr_info("M3_BOOT_END status=%d operations=%llu rm_linked=0 checkpoint_a=0\n",rc,index);
 return 0; /* Failed diagnostic leaves serial live for teardown, no retry. */
}
late_initcall(boot);
