/* SPDX-License-Identifier: MIT */
/* Shared HTTP/SSE gateway for ring-0 and same-component Linux controls. */
#include "http-service.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#define HEADER_BYTES (16U<<10)
#define BODY_BYTES (128U<<10)
#define WIRE_BYTES (1U<<20)
#define EVENT_BYTES (64U<<10)
#define EVENT_PREFIX 256U
#define EVENT_SUFFIX 64U
#define MAGIC 0x31534f4dU
/* Keep bounded HTTP workspaces and backend connections resident on both
 * platforms. The tokenizer and wire format are unchanged; allocating headers,
 * request bodies and SSE buffers must not add page allocation to each request. */
#define WIRE_SLOTS 64
static struct {unsigned busy,padding[13];void *backend;unsigned char data[WIRE_BYTES],head[HEADER_BYTES+64],body[BODY_BYTES],event[EVENT_PREFIX+EVENT_BYTES+EVENT_SUFFIX];}
 wire_slots[WIRE_SLOTS] __attribute__((aligned(64)));
static uint32_t *wire_acquire(unsigned *slot)
{
 for(unsigned i=0;i<WIRE_SLOTS;i++){
  unsigned free=0;
  if(__atomic_compare_exchange_n(&wire_slots[i].busy,&free,1,0,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED)){
   *slot=i;return(void *)wire_slots[i].data;
  }
 }
 return NULL;
}
static int read_all(void *sock,void *buffer,size_t bytes,const struct mos_http_ops *ops)
{while(bytes){int n=ops->read(sock,buffer,bytes);if(n<=0)return -1;buffer=(char *)buffer+n;bytes-=n;}return 0;}
static int write_all(void *sock,const void *buffer,size_t bytes,const struct mos_http_ops *ops)
{while(bytes){int n=ops->write(sock,buffer,bytes);if(n<=0)return -1;buffer=(const char *)buffer+n;bytes-=n;}return 0;}
static const char stream_header[]="HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
/* Preserve HTTP/SSE bytes while issuing one send per logical event. The
 * resident event buffer has prefix/suffix space, so payloads need no copy.
 * The first event carries HTTP headers; the last carries DONE and the zero
 * chunk. Both OS controls use this exact framing and send cadence. */
static int chunk(void *sock,char *data,size_t bytes,const struct mos_http_ops *ops,int first,int last)
{
 char size[32];int n=snprintf(size,sizeof(size),"%zx\r\n",bytes);
 size_t header=first?sizeof(stream_header)-1:0;
 char *begin=data-n-header;memcpy(begin,stream_header,header);memcpy(data-n,size,n);
 const char terminal[]="\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
 size_t suffix=last?sizeof(terminal)-1:2;memcpy(data+bytes,terminal,suffix);
 return write_all(sock,begin,header+n+bytes+suffix,ops);
}
static int json_response(void *sock,const char *json,const struct mos_http_ops *ops)
{char header[256];size_t bytes=strlen(json);int n=snprintf(header,sizeof(header),"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",bytes);return write_all(sock,header,n,ops)||write_all(sock,json,bytes,ops);}
int mos_http_serve(void *client,const struct mos_http_ops *ops)
{
 unsigned ids[64]={0},count=0,ended=0,wire_slot=0;void *backend=NULL;int result=-1;unsigned long long begin=0;
 uint32_t *wire=wire_acquire(&wire_slot);if(!wire)return -1;
 char *head=(char *)wire_slots[wire_slot].head,*body=(char *)wire_slots[wire_slot].body,*event=(char *)wire_slots[wire_slot].event+EVENT_PREFIX;
 size_t have=0,header_bytes=0,length=0;
 while(have<HEADER_BYTES){int n=ops->read(client,head+have,HEADER_BYTES-have);if(n<=0)goto out;have+=n;head[have]=0;char *end=strstr(head,"\r\n\r\n");if(end){header_bytes=end-head+4;break;}}
 if(!header_bytes)goto out;
 const char profile_path[]="GET /modelos_gateway_profile?op=";
 if(!strncmp(head,profile_path,sizeof(profile_path)-1)){
  unsigned long long values[6]={0};unsigned op=head[sizeof(profile_path)-1]=='1'?1:head[sizeof(profile_path)-1]=='0'?0:2;ops->profile(op,values);
  char json[512];snprintf(json,sizeof(json),"{\"tokenize_ns\":%llu,\"detokenize_ns\":%llu,\"envelope_ns\":%llu,\"requests\":%llu,\"total_cpu_ns\":%llu,\"tcp_ns\":%llu}",values[0],values[1],values[2],values[3],values[4],values[5]);result=json_response(client,json,ops);goto out;
 }
 if(strncmp(head,"POST /generate ",15)){
  result=json_response(client,!strncmp(head,"GET /server_info ",17)?"{\"internal_states\":[]}":"{}",ops);goto out;
 }
 begin=ops->cpu_clock();
 for(char *line=strstr(head,"\r\n");line&&line<head+header_bytes-2;){
  line+=2;char *end=strstr(line,"\r\n");if(!end)goto out;
  if((size_t)(end-line)>=15&&!strncasecmp(line,"Content-Length:",15)){
   char *at=line+15;while(at<end&&(*at==' '||*at=='\t'))at++;
   if(at==end)goto out;
   for(;at<end;at++){if(*at<'0'||*at>'9'||length>BODY_BYTES/10)goto out;length=length*10+*at-'0';}
  }
  if(end==line)break;line=end;
 }
 if(!length||length>BODY_BYTES||have-header_bytes>length)goto out;
 memcpy(body,head+header_bytes,have-header_bytes);
 if(read_all(client,body+have-header_bytes,length-(have-header_bytes),ops))goto out;
 int bytes=ops->open_text(body,length,wire,WIRE_BYTES);
 if(bytes<16||wire[0]!=MAGIC||wire[1]!=9||wire[2]!=(unsigned)bytes-16||!wire[3]||wire[3]>64)goto out;
 count=wire[3];unsigned at=4;
 for(unsigned i=0;i<count;i++){
  if(at+3>(unsigned)bytes/4)goto out;ids[i]=wire[at];unsigned tokens=wire[at+1];
  if(!ids[i]||tokens>(unsigned)bytes/4-at-3)goto out;at+=3+tokens;
 }
 /* The existing op-5 transport supports successive Request batches. Keep
  * one idle connection per resident slot, as the production Python gateway
  * already does. A partially drained or failed stream is never reused. */
 backend=wire_slots[wire_slot].backend;
 if(!backend){
  backend=ops->connect(7373);if(!backend)goto out;
  uint32_t handshake[4]={MAGIC,5,0,0};
  if(write_all(backend,handshake,sizeof(handshake),ops)||read_all(backend,handshake,sizeof(handshake),ops)||handshake[0]!=MAGIC||handshake[1]!=17||handshake[2]||handshake[3])goto out;
 }
 if(write_all(backend,wire,bytes,ops))goto out;
 int first=1;
 while(ended<count){
  uint32_t reply[4];if(read_all(backend,reply,sizeof(reply),ops)||reply[0]!=MAGIC)goto out;
  if(reply[1]!=16&&reply[1]!=17)goto out;
  int n=ops->event_text(reply[2],reply[1],reply[3],event,EVENT_BYTES);if(n<0)goto out;
  if(chunk(client,event,n,ops,first,reply[1]==17&&ended+1==count))goto out;first=0;
  if(reply[1]==17)ended++;
 }
 ops->complete(begin);begin=0;
 result=0;
out:
 if(begin)ops->complete(begin);
 if(backend){
  if(count&&ended==count)wire_slots[wire_slot].backend=backend;
  else{wire_slots[wire_slot].backend=NULL;ops->close(backend);}
 }
 for(unsigned i=0;i<count;i++)if(ids[i])ops->drop_text(ids[i]);
 __atomic_store_n(&wire_slots[wire_slot].busy,0,__ATOMIC_RELEASE);
 return result;
}
