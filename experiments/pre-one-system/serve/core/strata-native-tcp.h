/* SPDX-License-Identifier: MIT
 * Token-ID transport for the existing production CPU/GPU Strata adapter.
 * One Instance serializes Requests; this does not implement GPU batching.
 */
#include <linux/in.h>
#include <linux/net.h>
#include <net/net_namespace.h>
#include <net/tcp.h>
static struct l1_context strata_tcp_context;
static bool strata_tcp_live;
extern int modelos_strata_release_held(void);
bool modelos_strata_tcp_active(void){return smp_load_acquire(&strata_tcp_live);}
struct strata_tcp_request {struct socket *sock;u32 id;unsigned emitted;u64 send_ns;};
struct strata_tcp_header {__le32 magic,op,id,value;};
static int strata_tcp_bytes(struct socket *sock,void *data,size_t bytes,bool send)
{
 while(bytes){struct msghdr msg={.msg_flags=send?MSG_NOSIGNAL:0};struct kvec v={.iov_base=data,.iov_len=bytes};
  int n=send?kernel_sendmsg(sock,&msg,&v,1,bytes):kernel_recvmsg(sock,&msg,&v,1,bytes,0);
  if(n<=0)return n?n:-EPIPE;data=(char *)data+n;bytes-=n;
 }return 0;
}
static int strata_tcp_frame(struct socket *sock,u32 op,u32 id,u32 value)
{
 struct strata_tcp_header h={cpu_to_le32(0x31534f4d),cpu_to_le32(op),cpu_to_le32(id),cpu_to_le32(value)};
 return strata_tcp_bytes(sock,&h,sizeof(h),true);
}
static int strata_tcp_emit(void *opaque,u32 token)
{
 struct strata_tcp_request *r=opaque;u64 begin=ktime_get_ns();int ret=strata_tcp_frame(r->sock,16,r->id,token);
 r->send_ns+=ktime_get_ns()-begin;if(!ret)r->emitted++;return ret;
}
static int strata_tcp_main(void *unused)
{
 struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(7373),.sin_addr.s_addr=htonl(INADDR_ANY)};
 struct socket *listener=NULL;u64 admitted=0,released=0;int ret;
 ret=sock_create_kern(&init_net,AF_INET,SOCK_STREAM,IPPROTO_TCP,&listener);if(ret)return ret;
 ret=kernel_bind(listener,(struct sockaddr_unsized *)&address,sizeof(address));
 if(!ret)ret=kernel_listen(listener,8);if(ret){sock_release(listener);return ret;}
 pr_info("STRATA_TCP_READY port=7373 max_live=1 serialized=1 cpl=0 mm=none no_userspace=1\n");
 for(;;){
  struct socket *sock=NULL;struct strata_tcp_header h;__le32 budget;u32 *prompt=NULL;unsigned count=0;NV_STATUS result=NV_ERR_INVALID_ARGUMENT;
  ret=kernel_accept(listener,&sock,0);if(ret){msleep(20);continue;}
  sock->sk->sk_rcvtimeo=10*HZ;sock->sk->sk_sndtimeo=10*HZ;tcp_sock_set_nodelay(sock->sk);
  if(strata_tcp_bytes(sock,&h,sizeof(h),false) || le32_to_cpu(h.magic)!=0x31534f4d)goto close;
  u32 id=le32_to_cpu(h.id),op=le32_to_cpu(h.op);
  if(op==3){strata_tcp_frame(sock,17,id,0);goto close;}
  if(op==4){
   ret=modelos_strata_release_held();smp_store_release(&strata_tcp_live,false);
   strata_tcp_frame(sock,ret?19:17,id,ret?-ret:0);sock_release(sock);break;
  }
  count=le32_to_cpu(h.value);
  if(op!=1 || !id || !count || count>2048 || strata_tcp_bytes(sock,&budget,4,false) || !le32_to_cpu(budget) || le32_to_cpu(budget)>128)goto reject;
  prompt=kmalloc_array(count,sizeof(u32),GFP_KERNEL);if(!prompt)goto reject;
  if(strata_tcp_bytes(sock,prompt,count*4,false))goto close;
  for(unsigned n=0;n<count;n++){prompt[n]=le32_to_cpu((__force __le32)prompt[n]);if(prompt[n]>=248320)goto reject;}
  admitted++;struct strata_tcp_request request={.sock=sock,.id=id};
  u64 reset_begin=ktime_get_ns();ret=strata_request_reset();u64 reset_ns=ktime_get_ns()-reset_begin;
  if(!ret)result=strata_native_request(&strata_tcp_context,prompt,count,le32_to_cpu(budget),strata_tcp_emit,&request);
  /* Every native return has joined CPU workers and drained the graph; an
   * undrained graph panics while retaining the context for VFIO teardown. */
  released++;
  pr_info("STRATA_TCP_COST id=%u reset_ns=%llu send_ns=%llu\n",id,reset_ns,request.send_ns);
  pr_info("STRATA_TCP_REQUEST id=%u prompt=%u outputs=%u result=%u admitted=%llu released=%llu live=0 cpl=0 mm=none\n",id,count,request.emitted,result,admitted,released);
  if(ret || result!=NV_OK)strata_tcp_frame(sock,19,id,EIO);
  strata_tcp_frame(sock,17,id,ret || result!=NV_OK?2:0);goto close;
reject:
  strata_tcp_frame(sock,19,id,EINVAL);strata_tcp_frame(sock,17,id,2);
close:
  kfree(prompt);sock_release(sock);
 }
 sock_release(listener);pr_info("STRATA_TCP_DRAIN admitted=%llu released=%llu live=0\n",admitted,released);return 0;
}
static NV_STATUS strata_native_tcp_prepare(struct l1_context *context)
{
 strata_tcp_context=*context;smp_store_release(&strata_tcp_live,true);
 struct task_struct *task=kthread_create(strata_tcp_main,NULL,"strata/tcp");
 if(IS_ERR(task)){smp_store_release(&strata_tcp_live,false);return NV_ERR_INSUFFICIENT_RESOURCES;}
 kthread_bind(task,cpumask_last(cpu_online_mask));wake_up_process(task);return NV_OK;
}
