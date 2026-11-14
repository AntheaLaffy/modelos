/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_BLOCK_RING_H
#define MODELOS_BLOCK_RING_H
/* One cookie owns each virtio descriptor chain. Queue depth comes from the
 * device's descriptor count; different reads can retire out of order. */
struct role_block_request {u64 cookie;u32 bytes,active;};
static int role_block_find(const struct role_block_request *reads,unsigned slots) {
 for(unsigned i=0;i<slots;i++)if(!reads[i].active)return i;
 return -16;
}
static int role_block_begin_used(struct role_block_request *r,u64 cookie,u32 bytes) {
 if(r->active)return -16;
 if(!cookie)return -22;
 *r=(struct role_block_request){cookie,bytes,1};return 0;
}
static int role_block_begin(struct role_block_request *r,u64 cookie,u32 bytes) {
 if(!bytes||(bytes&511))return -22;
 return role_block_begin_used(r,cookie,bytes);
}
/* Writes and flushes return only the one-byte device-written status. */
static int role_block_begin_status(struct role_block_request *r,u64 cookie) {
 return role_block_begin_used(r,cookie,0);
}
/*0 success,1 fenced I/O error,-5 unknown ownership. Malformed/duplicate
 * entries leave the request active until the device reset fence. */
static int role_block_complete(struct role_block_request *r,u32 bytes,u8 status) {
 if(!r->active||status>2||!bytes||bytes>r->bytes+1||(!status&&bytes!=r->bytes+1))return -5;
 r->active=0;return status?1:0;
}
#endif
