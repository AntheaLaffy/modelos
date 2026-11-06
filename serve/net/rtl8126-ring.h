/* SPDX-License-Identifier: GPL-2.0-only */
/* Legacy 16-byte Realtek descriptors, as selected by r8169 for RTL8126A.
 * See RTL8169 datasheet 1.21 section 9.1 and pinned r8169_main.c. */
#ifndef MOS_RTL8126_RING_H
#define MOS_RTL8126_RING_H
#include "net.h"
#define R8126_N 256U
#define R8126_BUFFER 2048U
#define R8126_OWN (1U<<31)
#define R8126_EOR (1U<<30)
#define R8126_FIRST (1U<<29)
#define R8126_LAST (1U<<28)
#define R8126_RX_ERROR (15U<<19)
struct r8126_desc { mos_net_u32 flags, opts2; mos_net_u64 address; };
struct r8126_ring {
 struct r8126_desc *rx, *tx;
 unsigned char *rx_data, *tx_data;
 mos_net_u32 produced, published, completed, received;
 int reserved;
 size_t reserved_bytes;
};
static inline mos_net_u32 r8126_eor(unsigned i) { return i==R8126_N-1?R8126_EOR:0; }
static inline void r8126_ring_init(struct r8126_ring *r,mos_net_u64 rx_dma,mos_net_u64 tx_dma)
{
 r->produced=r->published=r->completed=r->received=0;r->reserved=-1;
 for(unsigned i=0;i<R8126_N;i++){
  r->rx[i]=(struct r8126_desc){R8126_OWN|r8126_eor(i)|R8126_BUFFER,0,rx_dma+i*R8126_BUFFER};
  r->tx[i]=(struct r8126_desc){r8126_eor(i),0,tx_dma+i*R8126_BUFFER};
 }
 __atomic_thread_fence(__ATOMIC_RELEASE);
}
static inline void r8126_reclaim(struct r8126_ring *r)
{
 while(r->completed!=r->published){
  unsigned i=r->completed%R8126_N;
  if(__atomic_load_n(&r->tx[i].flags,__ATOMIC_ACQUIRE)&R8126_OWN)break;
  r->completed++;
 }
}
static inline int r8126_tx_ready(struct r8126_ring *r)
{
 r8126_reclaim(r);
 return r->reserved<0&&(mos_net_u32)(r->produced-r->completed)<R8126_N;
}
static inline void *r8126_acquire(struct r8126_ring *r,size_t bytes)
{
 if(bytes<14||bytes>MOS_NET_FRAME_BYTES||!r8126_tx_ready(r))return 0;
 r->reserved=r->produced%R8126_N;r->reserved_bytes=bytes;
 return r->tx_data+r->reserved*R8126_BUFFER;
}
static inline int r8126_commit(struct r8126_ring *r,size_t bytes)
{
 int i=r->reserved;
 if(i<0||bytes<14||bytes>r->reserved_bytes)return -22;
 unsigned wire=bytes<60?60:bytes;
 if(wire>bytes)memset(r->tx_data+i*R8126_BUFFER+bytes,0,wire-bytes);
 r->tx[i].opts2=0;r->tx[i].flags=r8126_eor(i)|R8126_FIRST|R8126_LAST|wire;
 r->produced++;r->reserved=-1;return 0;
}
static inline unsigned r8126_publish(struct r8126_ring *r)
{
 unsigned count=r->produced-r->published;
 while(r->published!=r->produced){
  unsigned i=r->published++%R8126_N;
  __atomic_store_n(&r->tx[i].flags,r->tx[i].flags|R8126_OWN,__ATOMIC_RELEASE);
 }
 return count;
}
static inline int r8126_receive(struct r8126_ring *r,void *out,size_t capacity)
{
 for(unsigned budget=0;budget<R8126_N;budget++){
  unsigned i=r->received%R8126_N;
  mos_net_u32 flags=__atomic_load_n(&r->rx[i].flags,__ATOMIC_ACQUIRE);
  if(flags&R8126_OWN)return 0;
  unsigned bytes=flags&0x3fff;int copied=0;
  /* RX byte count includes FCS. Reject chains, errors, stripped VLANs and
   * lengths outside the one fixed DMA buffer before touching its payload. */
  if((flags&(R8126_FIRST|R8126_LAST))==(R8126_FIRST|R8126_LAST)&&
     !(flags&R8126_RX_ERROR)&&!(r->rx[i].opts2&(3U<<22))&&bytes>=18&&
     bytes<=R8126_BUFFER&&bytes-4<=MOS_NET_FRAME_BYTES&&bytes-4<=capacity){
   copied=bytes-4;memcpy(out,r->rx_data+i*R8126_BUFFER,copied);
  }
  r->rx[i].opts2=0;
  __atomic_store_n(&r->rx[i].flags,R8126_OWN|r8126_eor(i)|R8126_BUFFER,__ATOMIC_RELEASE);
  r->received++;
  if(copied)return copied;
 }
 return 0;
}
#endif
