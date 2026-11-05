// SPDX-License-Identifier: MIT
/* CPU-only transport fixture. HTTP parsing/SSE and production text algorithms
 * are the unchanged serve/cpu-text components. The in-memory backend produces
 * token 421 for every step; it makes no claim about inference performance.
 * This synchronous test owner is shared by the polled and Linux TCP images.
 */
#include <linux/delay.h>
#include <linux/init.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/kstrtox.h>
#include <linux/mm.h>
#include <linux/random.h>
#include <linux/sched/cputime.h>
#include <linux/vmalloc.h>
#include <asm/fpu/api.h>
#include <asm/irq_stack.h>
#ifndef CONFIG_MODELOS_POLL_NET
#include <linux/net.h>
#include <linux/netdevice.h>
#include <linux/inetdevice.h>
#include <linux/sockios.h>
#include <net/net_namespace.h>
#include <net/tcp.h>
#endif
#include "net.h"
#include "bridge.h"
#include "http-service.h"
#include "text-asset.h"
static unsigned fixture_subnet=3;
static int __init subnet_arg(char *s)
{unsigned n;if(kstrtouint(s,10,&n)||n<1||n>254)return 0;fixture_subnet=n;return 1;}
__setup("modelos_net_subnet=",subnet_arg);
static void *linear_memory,*table_memory,*text_stack;
void *mos_text_reserved_memory(unsigned int table){return table?table_memory:linear_memory;}
void __noreturn mos_text_kernel_trap(unsigned int code){panic("net fixture text trap %u",code);}
void __noreturn mos_net_panic(void){panic("net stack invariant");}
static int entropy_fill(unsigned char *out,size_t n){get_random_bytes(out,n);return 0;}
static unsigned long long fixture_cpu_clock(void){return task_sched_runtime(current);}
struct text_call {unsigned op,id,frame,value;const void *input;void *output;size_t bytes,capacity;int result;};
static noinline void text_dispatch(struct text_call *c)
{
 switch(c->op){
 case 0:c->result=mos_text_init(c->input,c->bytes,128);break;
 case 1:c->result=mos_text_http_open(c->input,c->bytes,c->output,c->capacity);break;
 case 2:c->result=mos_text_http_event(c->id,c->frame,c->value,c->output,c->capacity);break;
 case 3:mos_text_http_drop(c->id);break;
 case 4:mos_text_profile(c->value,c->output);break;
 }
}
#define TEXT_CALL_ARGUMENT , [arg1] "r" (call)
static int text_invoke(struct text_call *call)
{
 kernel_fpu_begin();
 call_on_stack((char *)text_stack+(512U<<10)-16,text_dispatch,ASM_CALL_ARG1,TEXT_CALL_ARGUMENT);
 kernel_fpu_end();return call->result;
}
static bool measuring;
static u64 send_cpu_ns,receive_parse_ns,received_requests,completed_requests,output_tokens,poll_cpu_ns;
static u64 first_receive,write_cpu_ns,flush_cpu_ns,write_calls;
static bool step_pending;
static void flush_step(void);
struct client {int index;
#ifndef CONFIG_MODELOS_POLL_NET
 struct socket *socket;
#endif
};
static struct {u32 reply[4],id,budget,position;unsigned offset;bool handshake,active;} backend;
static void poll_network(void)
{
#ifdef CONFIG_MODELOS_POLL_NET
 u64 start=measuring?fixture_cpu_clock():0;
 if(mos_net_poll(ktime_get_ns()))panic("net poll failed");
 if(start)poll_cpu_ns+=fixture_cpu_clock()-start;
#else
 cpu_relax();
#endif
}
static int backend_read(void *out,size_t n)
{
 if(step_pending){flush_step();step_pending=false;}
 if(!backend.offset){
  backend.reply[0]=0x31534f4d;backend.reply[2]=backend.id;
  if(backend.handshake){backend.reply[1]=17;backend.reply[2]=0;backend.reply[3]=0;backend.handshake=false;}
  else if(backend.active&&backend.position<backend.budget){backend.reply[1]=16;backend.reply[3]=421;backend.position++;if(measuring)output_tokens++;}
  else if(backend.active){backend.reply[1]=17;backend.reply[3]=0;backend.active=false;}
  else return -EIO;
 }
 n=min(n,sizeof(backend.reply)-backend.offset);memcpy(out,(u8 *)backend.reply+backend.offset,n);
 backend.offset=(backend.offset+n)%sizeof(backend.reply);return n;
}
static int backend_write(const void *data,size_t bytes)
{
 const u32 *w=data;
 if(bytes==16&&w[0]==0x31534f4d&&w[1]==5){backend.handshake=true;return bytes;}
 if(bytes<28||w[0]!=0x31534f4d||w[1]!=9||w[3]!=1||w[2]!=bytes-16||bytes!=(7+w[5])*4||w[6]>128)return -EINVAL;
 backend.id=w[4];backend.budget=w[6];backend.position=backend.offset=0;backend.active=true;return bytes;
}
static int stream_read(void *object,void *data,size_t bytes)
{
 if(object==&backend)return backend_read(data,bytes);
 struct client *c=object;u64 deadline=ktime_get_ns()+30ULL*NSEC_PER_SEC;
 for(;;){int n;
#ifdef CONFIG_MODELOS_POLL_NET
  n=mos_net_read(c->index,data,bytes);
#else
  struct msghdr msg={};struct kvec v={data,bytes};
  n=kernel_recvmsg(c->socket,&msg,&v,1,bytes,MSG_DONTWAIT);
#endif
  if(n!=-EAGAIN){if(n>0&&!first_receive)first_receive=ktime_get_ns();return n;}
  if(ktime_get_ns()>deadline)return -ETIMEDOUT;
  poll_network();cond_resched();
 }
}
static int stream_write(void *object,const void *data,size_t bytes)
{
 if(object==&backend)return backend_write(data,bytes);
 struct client *c=object;u64 deadline=ktime_get_ns()+30ULL*NSEC_PER_SEC;
 for(;;){int n;u64 start=measuring?fixture_cpu_clock():0;
#ifdef CONFIG_MODELOS_POLL_NET
  n=mos_net_write(c->index,data,bytes);

#else
  struct msghdr msg={.msg_flags=MSG_NOSIGNAL|MSG_DONTWAIT};struct kvec v={(void *)data,bytes};
  n=kernel_sendmsg(c->socket,&msg,&v,1,bytes);
#endif
  if(start){u64 elapsed=fixture_cpu_clock()-start;send_cpu_ns+=elapsed;write_cpu_ns+=elapsed;write_calls++;}
  if(n!=-EAGAIN)return n;
  if(ktime_get_ns()>deadline)return -ETIMEDOUT;
  poll_network();cond_resched();
 }
}
/* The fixture's one-token Step ends after all three HTTP chunk writes.
 * A production owner flushes once after every Request in its batch instead. */
static void flush_step(void)
{
#ifdef CONFIG_MODELOS_POLL_NET
 u64 start=measuring?fixture_cpu_clock():0;
 if(mos_net_flush(ktime_get_ns()))panic("net flush failed");
 if(start){u64 elapsed=fixture_cpu_clock()-start;send_cpu_ns+=elapsed;flush_cpu_ns+=elapsed;}
#endif
}
static void *connect_backend(unsigned short port){return port==7373?&backend:NULL;}
static void close_backend(void *p){memset(&backend,0,sizeof(backend));}
static int open_text(const void *in,size_t bytes,void *out,size_t capacity)
{
 struct text_call call={.op=1,.input=in,.bytes=bytes,.output=out,.capacity=capacity};int result=text_invoke(&call);
 if(measuring&&result>=0){receive_parse_ns+=ktime_get_ns()-first_receive;received_requests++;}return result;
}
static int event_text(unsigned id,unsigned op,unsigned value,void *out,size_t capacity)
{struct text_call call={.op=2,.id=id,.frame=op,.value=value,.output=out,.capacity=capacity};int result=text_invoke(&call);if(result>=0)step_pending=true;return result;}
static void drop_text(unsigned id){struct text_call call={.op=3,.id=id};text_invoke(&call);}
static void profile(unsigned op,unsigned long long out[6])
{
 if(op==0||op==1)measuring=false;
 if(op==1){write_cpu_ns=flush_cpu_ns=write_calls=0;
#ifdef CONFIG_MODELOS_POLL_NET
 mos_nic_stats(NULL,1);
#endif
 send_cpu_ns=receive_parse_ns=received_requests=completed_requests=output_tokens=poll_cpu_ns=0;}
 struct text_call call={.op=4,.value=op,.output=out};text_invoke(&call);
 out[4]=receive_parse_ns;out[5]=send_cpu_ns;
 if(op==2)pr_info("NET_FIXTURE_STATS send_cpu_ns=%llu receive_parse_ns=%llu parsed=%llu completed=%llu tokens=%llu wait_poll_cpu_ns=%llu\n",send_cpu_ns,receive_parse_ns,received_requests,completed_requests,output_tokens,poll_cpu_ns);
 if(op==2){
#ifdef CONFIG_MODELOS_POLL_NET
  struct mos_nic_stats n;mos_nic_stats(&n,0);
  pr_info("NET_NIC_STATS tx_frames=%llu tx_bytes=%llu tx_kicks=%llu rx_frames=%llu rx_kicks=%llu copy_bytes=%llu tx_kick_ns=%llu rx_kick_ns=%llu write_cpu_ns=%llu write_calls=%llu flush_cpu_ns=%llu\n",n.tx_frames,n.tx_bytes,n.tx_kicks,n.rx_frames,n.rx_kicks,n.copy_bytes,n.tx_kick_ns,n.rx_kick_ns,write_cpu_ns,write_calls,flush_cpu_ns);
#endif
 }
 if(op==1)measuring=true;
}
static void complete_request(unsigned long long begin){if(measuring)completed_requests++;}
static const struct mos_http_ops ops={.read=stream_read,.write=stream_write,.connect=connect_backend,.close=close_backend,.open_text=open_text,.event_text=event_text,.drop_text=drop_text,.profile=profile,.cpu_clock=fixture_cpu_clock,.complete=complete_request};
void __noreturn modelos_net_fixture_enter(void)
{
 set_cpus_allowed_ptr(current,cpumask_of(0));
 int result;struct mos_net_config cfg={.ipv4={10,253,fixture_subnet,15},.gateway={10,253,fixture_subnet,2},.prefix_len=24,.port=8000};
 linear_memory=vmalloc(512UL<<20);table_memory=vmalloc(4UL<<20);text_stack=vmalloc(512UL<<10);
 if(!linear_memory||!table_memory||!text_stack)panic("fixture boot memory");
 mos_text_set_entropy(entropy_fill);mos_text_set_clock(fixture_cpu_clock);
 void *asset=memremap(MODELOS_TEXT_ASSET_PHYS,MODELOS_TEXT_ASSET_BYTES,MEMREMAP_WB);
 if(!asset)panic("fixture asset");
 struct text_call call={.op=0,.input=asset,.bytes=MODELOS_TEXT_ASSET_BYTES};result=text_invoke(&call);memunmap(asset);
 if(result)panic("fixture tokenizer %d",result);
#ifdef CONFIG_MODELOS_POLL_NET
 result=mos_nic_init(cfg.mac);if(result)panic("fixture NIC %d",result);
 get_random_bytes(&cfg.random_seed,sizeof(cfg.random_seed));
 result=mos_net_init(&cfg,ktime_get_ns());if(result)panic("fixture TCP %d",result);
#else
 struct net_device *dev;struct ifreq ifr={};
 rtnl_lock();dev=dev_get_by_name(&init_net,"eth0");if(!dev)panic("fixture eth0");
 result=dev_open(dev,NULL);dev_put(dev);rtnl_unlock();if(result)panic("fixture dev_open %d",result);
 strscpy(ifr.ifr_name,"eth0",IFNAMSIZ);
 ((struct sockaddr_in *)&ifr.ifr_addr)->sin_family=AF_INET;
 memcpy(&((struct sockaddr_in *)&ifr.ifr_addr)->sin_addr.s_addr,cfg.ipv4,4);
 result=devinet_ioctl(&init_net,SIOCSIFADDR,&ifr);if(result)panic("fixture address %d",result);
 ((struct sockaddr_in *)&ifr.ifr_netmask)->sin_addr.s_addr=htonl(0xffffff00);
 result=devinet_ioctl(&init_net,SIOCSIFNETMASK,&ifr);if(result)panic("fixture netmask %d",result);
 struct socket *listener;struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(8000),.sin_addr.s_addr=htonl(INADDR_ANY)};
 result=sock_create_kern(&init_net,AF_INET,SOCK_STREAM,IPPROTO_TCP,&listener);if(result)panic("fixture socket");
 result=kernel_bind(listener,(struct sockaddr_unsized *)&address,sizeof(address));if(!result)result=kernel_listen(listener,128);
 if(result)panic("fixture listen %d",result);
#endif
 pr_info("NET_FIXTURE_READY polled=%u port=8000 owner=1 fixture_token=421 production_text=1 no_gpu=1\n",IS_ENABLED(CONFIG_MODELOS_POLL_NET));
 for(;;){struct client c={};first_receive=0;
#ifdef CONFIG_MODELOS_POLL_NET
  poll_network();c.index=mos_net_accept();
  if(c.index==-EAGAIN){cond_resched();continue;}if(c.index<0)panic("fixture accept %d",c.index);
#else
  result=kernel_accept(listener,&c.socket,O_NONBLOCK);
  if(result==-EAGAIN){cond_resched();continue;}if(result)panic("fixture accept %d",result);
  tcp_sock_set_nodelay(c.socket->sk);
#endif
  result=mos_http_serve(&c,&ops);flush_step();step_pending=false;
  /* Connection: close makes libcurl close after the terminal chunk. Let the
   * peer actively close before our FIN: TCP TIME_WAIT belongs to that peer,
   * rather than consuming a Request stream slot for 10 seconds. Keep a bounded
   * fallback for peers that wait for the server FIN. Same policy on Linux. */
  if(!result){
   u64 deadline=ktime_get_ns()+NSEC_PER_SEC;
   for(;;){char byte;int n;
#ifdef CONFIG_MODELOS_POLL_NET
    n=mos_net_read(c.index,&byte,1);
#else
    struct msghdr msg={};struct kvec v={&byte,1};
    n=kernel_recvmsg(c.socket,&msg,&v,1,1,MSG_DONTWAIT);
#endif
    if(n!=-EAGAIN||ktime_get_ns()>=deadline)break;
    poll_network();cond_resched();
   }
  }
#ifdef CONFIG_MODELOS_POLL_NET
  if(result)mos_net_abort(c.index);else mos_net_close(c.index);
#else
  sock_release(c.socket);
#endif
 }
}
