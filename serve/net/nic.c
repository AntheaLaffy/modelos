/* SPDX-License-Identifier: GPL-2.0-only */
/* One mos_nic ABI for the existing virtio and the physical RTL8126 rings. */
#define mos_nic_init virtio_init
#define mos_nic_poll virtio_poll
#define mos_nic_receive virtio_receive
#define mos_nic_tx_ready virtio_tx_ready
#define mos_nic_send virtio_send
#define mos_nic_tx_acquire virtio_tx_acquire
#define mos_nic_tx_commit virtio_tx_commit
#define mos_nic_flush virtio_flush
#define mos_nic_stats virtio_stats
#define role_nic_arm virtio_arm
#define role_nic_disarm virtio_disarm
#include MODELOS_VIRTIO_NIC_SOURCE
#undef mos_nic_init
#undef mos_nic_poll
#undef mos_nic_receive
#undef mos_nic_tx_ready
#undef mos_nic_send
#undef mos_nic_tx_acquire
#undef mos_nic_tx_commit
#undef mos_nic_flush
#undef mos_nic_stats
#undef role_nic_arm
#undef role_nic_disarm
/* The stats macro also renamed its C struct tag inside net.h. */
#define mos_nic_stats virtio_stats
#include "rtl8126.c"
#undef mos_nic_stats
static bool physical_nic;
int mos_nic_init(u8 mac[6])
{
 physical_nic=pci_get_device(0x10ec,0x8126,NULL)!=NULL;
 return physical_nic?r8126_init(mac):virtio_init(mac);
}
void mos_nic_poll(void){if(physical_nic)r8126_poll();else virtio_poll();}
int mos_nic_receive(void *out,size_t n){return physical_nic?r8126_receive_frame(out,n):virtio_receive(out,n);}
int mos_nic_tx_ready(void){return physical_nic?r8126_ready_tx():virtio_tx_ready();}
void *mos_nic_tx_acquire(size_t n){return physical_nic?r8126_acquire_tx(n):virtio_tx_acquire(n);}
int mos_nic_tx_commit(size_t n){return physical_nic?r8126_commit_tx(n):virtio_tx_commit(n);}
int mos_nic_send(const void *p,size_t n){return physical_nic?r8126_send(p,n):virtio_send(p,n);}
void mos_nic_flush(void){if(physical_nic)r8126_flush();else virtio_flush();}
void mos_nic_stats(struct virtio_stats *out,int reset)
{
 if(!physical_nic){virtio_stats(out,reset);return;}
 if(out)*out=r8126_counters;if(reset)memset(&r8126_counters,0,sizeof(r8126_counters));
}
/* RTL8126 stays polled while idle. Never HLT without a qualified NIC wake. */
int role_nic_arm(void){return physical_nic?0:virtio_arm();}
void role_nic_disarm(void){if(!physical_nic)virtio_disarm();}
