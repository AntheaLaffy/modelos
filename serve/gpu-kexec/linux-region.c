// SPDX-License-Identifier: GPL-2.0
/* Full-Linux comparison only: expose named KHO data read-only to the client. */
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/memblock.h>
#include <linux/kexec_handover.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
struct region {struct miscdevice dev;phys_addr_t start,bytes;};
static int region_mmap(struct file *f,struct vm_area_struct *v)
{
 struct region *r=container_of(f->private_data,struct region,dev);
 u64 off=(u64)v->vm_pgoff<<PAGE_SHIFT,len=v->vm_end-v->vm_start;
 if((v->vm_flags&VM_WRITE)||off>r->bytes||len>r->bytes-off)return -EINVAL;
 vm_flags_clear(v,VM_MAYWRITE);
 vm_flags_set(v,VM_DONTEXPAND|VM_DONTDUMP);
 return remap_pfn_range(v,v->vm_start,(r->start>>PAGE_SHIFT)+v->vm_pgoff,len,v->vm_page_prot);
}
static const struct file_operations ops={.owner=THIS_MODULE,.mmap=region_mmap};
static struct region regions[]={
 {.dev={.minor=MISC_DYNAMIC_MINOR,.name="kexec-image",.fops=&ops,.mode=0400}},
 {.dev={.minor=MISC_DYNAMIC_MINOR,.name="kexec-request",.fops=&ops,.mode=0400}}
};
static int __init load(void)
{
 const char *names[]={"modelos-image","modelos-request"};int ret;
 if(!is_kho_boot())return -ENODEV;
 for(unsigned i=0;i<ARRAY_SIZE(regions);i++){
  struct region *r=&regions[i];
  if(!reserve_mem_find_by_name(names[i],&r->start,&r->bytes)){ret=-ENODEV;goto fail;}
  ret=misc_register(&r->dev);if(ret)goto fail;
  pr_info("KEXEC_LINUX_REGION name=%s phys=%pa bytes=%pa kho_boot=1\n",names[i],&r->start,&r->bytes);
  continue;
fail:while(i)misc_deregister(&regions[--i].dev);return ret;
 }
 return 0;
}
static void __exit unload(void){for(unsigned i=0;i<ARRAY_SIZE(regions);i++)misc_deregister(&regions[i].dev);}
module_init(load);module_exit(unload);MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Read-only named KHO region adapter for Linux comparison");
