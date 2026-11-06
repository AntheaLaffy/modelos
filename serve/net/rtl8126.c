/* SPDX-License-Identifier: GPL-2.0-only */
/* Polled RTL8126A (10ec:8126). Register/PHY sequences adapted from Linux
 * 6636bb507 r8169_main.c, r8169_phy_config.c and realtek_main.c.
 * NOT HARDWARE TESTED. QEMU does not emulate this chip. */
#include "rtl8126-ring.h"
#include "rtl8126-firmware-data.h"
static struct pci_dev *r8126_device;
static volatile u8 *r8126_bar;
static struct r8126_ring r8126_ring;
static u64 r8126_dma[4];
static struct mos_nic_stats r8126_counters;
static bool r8126_ready;
static u8 r8126_r8(unsigned n){return readb(r8126_bar+n);}
static u16 r8126_r16(unsigned n){return readw(r8126_bar+n);}
static u32 r8126_r32(unsigned n){return readl(r8126_bar+n);}
static void r8126_w8(unsigned n,u8 v){writeb(v,r8126_bar+n);}
static void r8126_w16(unsigned n,u16 v){writew(v,r8126_bar+n);}
static void r8126_w32(unsigned n,u32 v){writel(v,r8126_bar+n);}
static int r8126_wait(unsigned reg,u32 mask,bool set,unsigned us)
{
 for(unsigned n=0;n<us/10+1;n++){
  if(!!(r8126_r32(reg)&mask)==set)return 0;udelay(10);
 }
 return -ETIMEDOUT;
}
static u16 r8126_mac_read(unsigned reg){r8126_w32(0xb0,reg<<15);return r8126_r32(0xb0);}
static void r8126_mac_write(unsigned reg,u16 v){r8126_w32(0xb0,(1U<<31)|(reg<<15)|v);}
static void r8126_mac_modify(unsigned reg,u16 clear,u16 set){r8126_mac_write(reg,(r8126_mac_read(reg)&~clear)|set);}
static int r8126_phy_read(unsigned reg)
{
 r8126_w32(0xb8,reg<<15);
 int rc=r8126_wait(0xb8,1U<<31,true,1000);return rc?rc:r8126_r32(0xb8)&65535;
}
static int r8126_phy_write(unsigned reg,u16 value)
{
 r8126_w32(0xb8,(1U<<31)|(reg<<15)|value);
 return r8126_wait(0xb8,1U<<31,false,1000);
}
static int r8126_phy_modify(unsigned reg,u16 clear,u16 set)
{
 int v=r8126_phy_read(reg);return v<0?v:r8126_phy_write(reg,(v&~clear)|set);
}
#include "rtl8126-firmware.h"
static int r8126_csi_modify(unsigned reg,u32 clear,u32 set)
{
 u32 func=(r8126_device->devfn&7)<<16;
 r8126_w32(0x68,reg|0xf000|func);
 int rc=r8126_wait(0x68,1U<<31,true,10000);if(rc)return rc;
 u32 value=r8126_r32(0x64);
 r8126_w32(0x64,(value&~clear)|set);r8126_w32(0x68,(1U<<31)|reg|0xf000|func);
 return r8126_wait(0x68,1U<<31,false,10000);
}
static int r8126_fifo_ready(void)
{
 for(unsigned n=0;n<100;n++){if(r8126_r8(0xd3)&2)return 0;udelay(42);}
 return -ETIMEDOUT;
}
static int r8126_reset(void)
{
 r8126_w32(0x38,0);r8126_w32(0x3c,~0U);
 r8126_w8(0x37,0x10);
 for(unsigned i=0;i<1000;i++){if(!(r8126_r8(0x37)&0x10))return 0;udelay(100);}
 return -ETIMEDOUT;
}
static int r8126_hw(unsigned xid)
{
 int rc;
 /* Configuration unlock, ASPM/clock request disabled for polled ownership. */
 r8126_w8(0x50,0xc0);r8126_w8(0x34,0);r8126_w8(0x56,r8126_r8(0x56)&~1U);
 r8126_mac_modify(0xe092,0x00ff,0);
 r8126_w32(0xf0,r8126_r32(0xf0)|(1U<<19));udelay(2000);
 r8126_w8(0x37,0);udelay(1000);r8126_w8(0xd3,r8126_r8(0xd3)&~0x80U);
 r8126_mac_modify(0xe8de,1U<<14,0);if((rc=r8126_fifo_ready()))return rc;
 r8126_mac_write(0xc0aa,0x07d0);r8126_mac_write(0xc0a6,0x0150);r8126_mac_write(0xc01e,0x5555);
 if((rc=r8126_fifo_ready()))return rc;
 if((rc=r8126_csi_modify(0x890,1,0))||
    (rc=r8126_csi_modify(0x70c,0xff000000,0x27000000)))return rc;
 /* rtl8126a_hw_phy_config: patch, power/10M, legacy-force, ALDPS and EEE. */
 const u8 *fw=xid==0x649?r8126_fw2:r8126_fw3;
 unsigned fw_bytes=xid==0x649?sizeof(r8126_fw2):sizeof(r8126_fw3);
 r8126_w8(0x6f,r8126_r8(0x6f)|0xc0);
 if((rc=r8126_phy_modify(0xa400,0x0c00,0)))return rc;
 if((rc=r8126_firmware(fw,fw_bytes)))return rc;
 for(unsigned i=0;;i++){
  int value=r8126_phy_read(0xa400);if(value<0)return value;
  if(!(value&0x8000))break;if(i==12)return -ETIMEDOUT;udelay(50000);
 }
 static const u16 phy[][3]={
  {0xa442,0,1U<<11},{0xa5b4,1U<<15,0},{0xa430,1U<<2,0},
  {0xa6d8,0x0010,0},{0xa428,0x0080,0},{0xa4a2,0x0200,0},
  {0xa408,0xffff,0x0141},{0xa412,0x0300,0x0200},
  {0xa5d4,0x1180,0x0180}, /* 2.5G/5G advertised, no 10G. */
 };
 for(unsigned i=0;i<sizeof(phy)/sizeof(*phy);i++)if((rc=r8126_phy_modify(phy[i][0],phy[i][1],phy[i][2])))return rc;
 if((rc=r8126_phy_write(0xa400,0x1200)))return rc;
 /* RTL8126 selects the legacy descriptor format, one RX and one TX queue. */
 for(unsigned i=0xa00;i<0xa80;i+=4)r8126_w32(i,0);
 r8126_w16(0x7a,0);r8126_mac_modify(0xea84,0,3);
 r8126_w8(0x54,r8126_r8(0x54)&~0x20U);r8126_w16(0x382,0x221b);
 r8126_w32(0x4500,0);r8126_w16(0x4800,0);
 r8126_w8(0x52,r8126_r8(0x52)&~0x10U);
 r8126_mac_write(0xc140,0xffff);r8126_mac_write(0xc142,0xffff);
 static const u16 mac[][3]={
  {0xd40a,0x10,0},{0xd3e2,0x0fff,0x03a9},{0xd3e4,0x00ff,0},
  {0xe860,0,0x80},{0xeb58,1,0},{0xe614,0x0700,0x0400},
  {0xe63e,0x0c30,0x0020},{0xc0b4,0,0x000c},{0xeb6a,0xff,0x33},
  {0xeb50,0x03e0,0x40},{0xe056,0xf0,0},{0xe040,0x1000,3},
  {0xea1c,0x0307,1},{0xe0c0,0x4f0f,0x4403},{0xe052,0x80,0x68},
  {0xd430,0x0fff,0x047f},{0xc0ac,0,0x1f80},
 };
 r8126_w8(0xd8,r8126_r8(0xd8)&~2U);
 for(unsigned i=0;i<sizeof(mac)/sizeof(*mac);i++)r8126_mac_modify(mac[i][0],mac[i][1],mac[i][2]);
 r8126_mac_modify(0xeb54,0,1);udelay(1);r8126_mac_modify(0xeb54,1,0);
 r8126_w16(0x1880,r8126_r16(0x1880)&~0x30U);r8126_mac_write(0xe098,0xc302);
 for(unsigned i=0;;i++){if(!(r8126_mac_read(0xe00e)&(1U<<13)))break;if(i==10)return -ETIMEDOUT;udelay(1000);}
 r8126_w32(0xf0,r8126_r32(0xf0)&~(1U<<19));
 r8126_w16(0xe0,0); /* No RX checksum/VLAN offloads. smoltcp owns checksums. */
 r8126_w16(0xda,R8126_BUFFER+1);
 r8126_w32(0x24,r8126_dma[1]>>32);r8126_w32(0x20,r8126_dma[1]);
 r8126_w32(0xe8,r8126_dma[0]>>32);r8126_w32(0xe4,r8126_dma[0]);
 r8126_w8(0x50,0);(void)r8126_r8(0x37);
 r8126_w32(0x08,0);r8126_w32(0x0c,0); /* No multicast subscription. */
 r8126_w32(0x44,(8U<<27)|(7U<<8)|(1U<<11)|0x0a); /* MyPhys+broadcast. */
 r8126_w32(0x40,(7U<<8)|(3U<<24)|(1U<<7));
 __atomic_thread_fence(__ATOMIC_RELEASE);r8126_w8(0x37,0x0c);
 r8126_mac_modify(0xe8de,1U<<14,0);if((rc=r8126_fifo_ready()))return rc;
 r8126_mac_modify(0xe8de,0,1U<<15);if((rc=r8126_fifo_ready()))return rc;
 r8126_w32(0x38,0);r8126_w32(0x3c,~0U);return 0;
}
static int r8126_init(u8 mac[6])
{
 if(r8126_device)return -EBUSY;
 r8126_device=pci_get_device(0x10ec,0x8126,NULL);if(!r8126_device)return -ENODEV;
 /* D0 and PCIe ASPM disabled before MMIO; firmware assigned all BARs. */
 unsigned pm=pci_find_capability(r8126_device,1),pcie=pci_find_capability(r8126_device,0x10);
 if(pm)role_cfg_write(r8126_device->bdf,pm+4,role_cfg_read(r8126_device->bdf,pm+4)&~3U);
 if(pcie)role_cfg_write(r8126_device->bdf,pcie+16,role_cfg_read(r8126_device->bdf,pcie+16)&~0x103U);
 pci_enable_device(r8126_device);pci_intx(r8126_device,0);pci_clear_master(r8126_device);
 for(unsigned b=0;b<6;b++)if(r8126_device->flags[b]&IORESOURCE_MEM&&r8126_device->length[b]>=0x604c){
  r8126_bar=pci_iomap_range(r8126_device,b,0,0x604c);if(r8126_bar)break;
 }
 int rc=-ENODEV;if(!r8126_bar)goto fail;
 unsigned xid=(r8126_r32(0x40)>>20)&0x7cf;
 if(xid!=0x649&&xid!=0x64a){rc=-ENOTSUPP;goto fail;}
 if((rc=r8126_reset()))goto fail;
 for(unsigned i=0;i<6;i++)mac[i]=r8126_r8(i);
 unsigned any=0;for(unsigned i=0;i<6;i++)any|=mac[i];
 if(!any||(mac[0]&1)){rc=-EINVAL;goto fail;}
 unsigned sizes[4]={R8126_N*16,R8126_N*16,R8126_N*R8126_BUFFER,R8126_N*R8126_BUFFER};
 for(unsigned i=0;i<4;i++){r8126_dma[i]=mos_role_dma_alloc(sizes[i],4096);if(!r8126_dma[i]){rc=-ENOMEM;goto fail;}memset(role_va(r8126_dma[i]),0,sizes[i]);}
 r8126_ring.rx=role_va(r8126_dma[0]);r8126_ring.tx=role_va(r8126_dma[1]);
 r8126_ring.rx_data=role_va(r8126_dma[2]);r8126_ring.tx_data=role_va(r8126_dma[3]);
 r8126_ring_init(&r8126_ring,r8126_dma[2],r8126_dma[3]);pci_set_master(r8126_device);
 if((rc=r8126_hw(xid)))goto fail;
 role_puts(r8126_firmware_licence);
 r8126_ready=true;role_puts("ROLE_RTL8126_READY polled model-object-DMA irq=0 HARDWARE_UNTESTED xid=");role_hex(xid);role_puts("\n");return 0;
fail:
 /* Unconfirmed reset means the device can still own these objects. */
 if(r8126_bar&&r8126_reset()){role_puts("RTL8126 reset failed; DMA retained\n");role_halt();}
 pci_clear_master(r8126_device);
 for(unsigned i=0;i<4;i++)if(r8126_dma[i]){if(mos_role_dma_free(r8126_dma[i]))role_runtime_fault();r8126_dma[i]=0;}
 pci_disable_device(r8126_device);r8126_device=NULL;r8126_bar=NULL;return rc;
}
static void r8126_poll(void){if(r8126_ready)r8126_reclaim(&r8126_ring);}
static int r8126_ready_tx(void){return r8126_ready&&r8126_tx_ready(&r8126_ring);}
static void *r8126_acquire_tx(size_t bytes){return r8126_ready?r8126_acquire(&r8126_ring,bytes):NULL;}
static int r8126_commit_tx(size_t bytes)
{
 if(!r8126_ready)return -ENODEV;
 int rc=r8126_commit(&r8126_ring,bytes);
 if(!rc){r8126_counters.tx_frames++;r8126_counters.tx_bytes+=bytes;}return rc;
}
static void r8126_flush(void)
{
 if(!r8126_ready)return;
 if(r8126_publish(&r8126_ring)){
  u64 begin=role_now_ns();dma_wmb();r8126_w16(0x90,1);r8126_counters.tx_kicks++;
  r8126_counters.tx_kick_ns+=role_now_ns()-begin;
 }
}
static int r8126_receive_frame(void *out,size_t bytes)
{
 if(!r8126_ready)return -ENODEV;
 int n=r8126_receive(&r8126_ring,out,bytes);
 if(n>0)r8126_counters.rx_frames++;return n;
}
static int r8126_send(const void *frame,size_t bytes)
{
 void *p=r8126_acquire_tx(bytes);
 if(!p)return bytes<14||bytes>MOS_NET_FRAME_BYTES?-EMSGSIZE:-EAGAIN;
 memcpy(p,frame,bytes);r8126_counters.copy_bytes+=bytes;
 int rc=r8126_commit_tx(bytes);r8126_flush();return rc;
}
