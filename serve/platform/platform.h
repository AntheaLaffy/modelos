/* SPDX-License-Identifier: MIT */
/* Role primitives for the unmodified replay protocol and production packets. */
#ifndef MODELOS_ROLE_GPU_PLATFORM_H
#define MODELOS_ROLE_GPU_PLATFORM_H
#include "nic-platform.h"
#include <linux/unaligned.h>
#include <linux/limits.h>
#include <linux/sizes.h>
#include <linux/time64.h>
#include <linux/modelos_m3.h>
#include <linux/pci_regs.h>
#include "core.h"
#undef pr_info
#undef pr_err
#undef pr_warn
#undef panic
void role_printf(const char *,...) __printf(1,2);
void role_panic(const char *,...) __printf(1,2) __noreturn;
#define pr_info(...) role_printf(__VA_ARGS__)
#define pr_err(...) role_printf(__VA_ARGS__)
#define pr_warn(...) role_printf(__VA_ARGS__)
#define panic(...) role_panic(__VA_ARGS__)
#define ktime_get_ns role_now_ns
#define ktime_get_real_ns role_now_ns
#define cpu_relax role_pause
#undef __va
#define __va(p) role_va(p)
#undef cond_resched
#define cond_resched() role_pause()
static int role_kstrtoull(const char *s,unsigned base,unsigned long long *out){u64 n=0;for(;*s;s++){unsigned d=*s>='0'&&*s<='9'?*s-'0':99;if(d>=10)return -EINVAL;if(n>(~0ULL-d)/10)return -EINVAL;n=n*10+d;}*out=n;return 0;}
static int role_kstrtouint(const char *s,unsigned base,unsigned *out){u64 n;int rc=role_kstrtoull(s,base,&n);if(rc||n>~0U)return -EINVAL;*out=n;return 0;}
static char *role_strsep(char **s,const char *delim){if(!*s)return NULL;char *p=*s,*q=p;while(*q&&!strchr(delim,*q))q++;if(*q){*q=0;*s=q+1;}else *s=NULL;return p;}
#define kstrtoull role_kstrtoull
#define kstrtouint role_kstrtouint
#define strsep role_strsep
#define __setup(a,b)
static void usleep_range(unsigned lo,unsigned hi){udelay(lo);}
static void msleep(unsigned ms){while(ms--)udelay(1000);}
static void clflush_cache_range(void *p,unsigned n){u64 a=(u64)p&~63UL,end=(u64)p+n;for(;a<end;a+=64)asm volatile("clflush (%0)"::"r"(a):"memory");asm volatile("mfence":::"memory");}
static void *role_mapping(u64 a,u64 n){return n&&a<ROLE_DIRECT_LIMIT&&n<=ROLE_DIRECT_LIMIT-a?role_mmio_map(a,n,false):NULL;}
#define ioremap role_mapping
#define ioremap_wc(a,n) role_mmio_map(a,n,true)
#define memremap(a,n,f) role_mapping(a,n)
#define iounmap(p) ((void)0)
#define memunmap(p) ((void)0)
#define MEMREMAP_WB 1
#define pci_iomap(p,b,n) role_pci_iomap_range(p,b,0,n?n:p->length[b])
static u64 pci_resource_start(struct pci_dev *p,unsigned b){return p->bar[b];}
static int pci_read_config_word(struct pci_dev *p,unsigned o,u16 *v){*v=role_cfg_read(p->bdf,o)>>((o&3)*8);return 0;}
static int pci_write_config_dword(struct pci_dev *p,unsigned o,u32 v){role_cfg_write(p->bdf,o,v);return 0;}
static int pci_write_config_word(struct pci_dev *p,unsigned o,u16 v){u32 shift=(o&3)*8,old=role_cfg_read(p->bdf,o);role_cfg_write(p->bdf,o,(old&~(65535U<<shift))|((u32)v<<shift));return 0;}
static int pci_write_config_byte(struct pci_dev *p,unsigned o,u8 v){u32 shift=(o&3)*8,old=role_cfg_read(p->bdf,o);role_cfg_write(p->bdf,o,(old&~(255U<<shift))|((u32)v<<shift));return 0;}
#define pci_domain_nr(bus) 0
#define pci_name(p) "role-GPU"
#define for_each_pci_dev(p) for(p=pci_get_device(0x10de,0x2b85,NULL);p;p=NULL)
#define dma_set_mask_and_coherent(d,m) 0
#define DMA_BIT_MASK(n) (~0ULL)
int role_gpu_msix(struct pci_dev *);
int m3_role_boot(void);
int role_gpu_image_load(void);
int role_cpu_post(unsigned,void (*)(void *),void *,u64);
int role_cpu_done(unsigned);
u64 role_next_boundary(void);
extern bool role_has_gpu;
extern const u32 *role_fixture_input,*role_fixture_output;
extern unsigned role_fixture_inputs,role_fixture_outputs;
extern u64 role_linear_phys,role_table_phys,role_tokenizer_phys,role_tokenizer_bytes;
#endif
