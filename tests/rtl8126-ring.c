/* SPDX-License-Identifier: GPL-2.0-only */
#include <assert.h>
#include <string.h>
#include <stdio.h>
#include "../serve/net/rtl8126-ring.h"
static struct r8126_desc rx[R8126_N],tx[R8126_N];
static unsigned char rx_data[R8126_N*R8126_BUFFER],tx_data[R8126_N*R8126_BUFFER];
int main(void)
{
 struct r8126_ring r={.rx=rx,.tx=tx,.rx_data=rx_data,.tx_data=tx_data};
 unsigned char out[2048];
 r8126_ring_init(&r,0x1234000000ULL,0x5678000000ULL);
 assert(sizeof(rx[0])==16&&rx[255].address==0x1234000000ULL+255*2048);
 assert(rx[255].flags&R8126_EOR);
 assert(!r8126_acquire(&r,13)&&!r8126_acquire(&r,1537));
 assert(r8126_acquire(&r,14)==tx_data);
 assert(!r8126_acquire(&r,14)&&r8126_commit(&r,15)==-22);
 memset(tx_data,0xa5,60);assert(!r8126_commit(&r,14));
 for(unsigned i=14;i<60;i++)assert(tx_data[i]==0);
 assert(!(tx[0].flags&R8126_OWN));
 r8126_reclaim(&r);assert(r.completed==0);
 assert(r8126_publish(&r)==1&&r8126_publish(&r)==0);
 assert(tx[0].flags==(R8126_OWN|R8126_FIRST|R8126_LAST|60));
 r8126_reclaim(&r);assert(r.completed==0);
 tx[0].flags&=~R8126_OWN;r8126_reclaim(&r);assert(r.completed==1);
 /* Multiple physical wraps and unsigned counter wrap use the same code. */
 r.produced=r.published=r.completed=0xffffff00U;
 for(unsigned round=0;round<5;round++){
  for(unsigned i=0;i<R8126_N;i++){
   assert(r8126_acquire(&r,1536));assert(!r8126_commit(&r,1536));
  }
  assert(!r8126_tx_ready(&r)&&!r8126_acquire(&r,14));
  assert(r8126_publish(&r)==R8126_N);
  for(unsigned i=0;i<R8126_N;i++)tx[i].flags&=~R8126_OWN;
  r8126_reclaim(&r);assert(r.produced==r.completed);
 }
 assert(tx[255].flags&R8126_EOR);
 memset(rx_data,0x5a,sizeof(rx_data));memset(out,0xcc,sizeof(out));
 assert(!r8126_receive(&r,out,sizeof(out)));
 for(unsigned i=0;i<3*R8126_N;i++){
  unsigned n=i%R8126_N;
  rx[n].flags=r8126_eor(n)|R8126_FIRST|R8126_LAST|64;
  assert(r8126_receive(&r,out,sizeof(out))==60);
  assert(out[0]==0x5a&&out[59]==0x5a&&out[60]==0xcc);
  assert(rx[n].flags==(R8126_OWN|r8126_eor(n)|R8126_BUFFER));
 }
 unsigned bad[]={17|R8126_FIRST|R8126_LAST,2049|R8126_FIRST|R8126_LAST,1541|R8126_FIRST|R8126_LAST,64|R8126_RX_ERROR|R8126_FIRST|R8126_LAST,64|R8126_FIRST,64|R8126_LAST};
 for(unsigned i=0;i<sizeof(bad)/sizeof(*bad);i++){
  unsigned n=r.received%R8126_N;rx[n].flags=bad[i];
  assert(!r8126_receive(&r,out,59));assert(rx[n].flags&R8126_OWN);
 }
 unsigned n=r.received%R8126_N;
 rx[n].flags=R8126_FIRST|R8126_LAST|64;rx[n].opts2=1U<<22;
 assert(!r8126_receive(&r,out,sizeof(out))&&rx[n].opts2==0);
 n=r.received%R8126_N;rx[n].flags=R8126_FIRST|R8126_LAST|64;
 assert(!r8126_receive(&r,out,59));
 puts("RTL8126_RING_PASS: DMA64, ownership, full, batching, padding, TX/RX wraps, u32 wrap, FCS, malformed/oversize/VLAN drops");
}
