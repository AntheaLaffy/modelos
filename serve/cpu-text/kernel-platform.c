/* SPDX-License-Identifier: MIT */
/* Dedicated ring-0 text context; GPU work remains in the Rust object service. */
#include <linux/init.h>
#include <linux/io.h>
#include <linux/delay.h>
#include <linux/kthread.h>
#include <linux/mm.h>
#include <linux/mutex.h>
#include <linux/net.h>
#include <linux/random.h>
#include <linux/sched/cputime.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <net/net_namespace.h>
#include <net/tcp.h>
#include <asm/fpu/api.h>
#include <asm/irq_stack.h>
#include "bridge.h"
#include "http-service.h"
#include "text-asset.h"
static DEFINE_MUTEX(text_lock);
static void *linear_memory,*table_memory,*text_stack;
static bool profile_enabled;
static atomic64_t text_cpu=ATOMIC64_INIT(0),text_tcp=ATOMIC64_INIT(0);
void *mos_text_reserved_memory(unsigned int table){return table?table_memory:linear_memory;}
void __noreturn mos_text_kernel_trap(unsigned int code){panic("production text component trap %u",code);}
static unsigned long long text_cpu_clock(void){return task_sched_runtime(current);}
static int entropy_fill(unsigned char *destination,size_t bytes){get_random_bytes(destination,bytes);return 0;}
struct text_call {unsigned op,id,frame,value;const void *input;void *output;size_t bytes,capacity;int result;};
static noinline void text_dispatch(struct text_call *call)
{
 switch(call->op){
 case 0:call->result=mos_text_init(call->input,call->bytes,128);break;
 case 1:call->result=mos_text_http_open(call->input,call->bytes,call->output,call->capacity);break;
 case 2:call->result=mos_text_http_event(call->id,call->frame,call->value,call->output,call->capacity);break;
 case 3:mos_text_http_drop(call->id);break;
 case 4:mos_text_profile(call->value,call->output);break;
 }
}
#define TEXT_CALL_ARGUMENT , [arg1] "r" (call)
static int text_invoke(struct text_call *call)
{
 mutex_lock(&text_lock);kernel_fpu_begin();
 call_on_stack((char *)text_stack+(512U<<10)-16,text_dispatch,ASM_CALL_ARG1,TEXT_CALL_ARGUMENT);
 kernel_fpu_end();mutex_unlock(&text_lock);return call->result;
}
static void *allocate(size_t bytes){return kvmalloc(bytes,GFP_KERNEL);}
static void release(void *memory){kvfree(memory);}
static int socket_read(void *socket,void *data,size_t bytes)
{
 struct msghdr message={};struct kvec vector={data,bytes};u64 start=READ_ONCE(profile_enabled)?text_cpu_clock():0;
 int result=kernel_recvmsg(socket,&message,&vector,1,bytes,0);if(start)atomic64_add(text_cpu_clock()-start,&text_tcp);return result;
}
static int socket_write(void *socket,const void *data,size_t bytes)
{
 struct msghdr message={.msg_flags=MSG_NOSIGNAL};struct kvec vector={(void *)data,bytes};u64 start=READ_ONCE(profile_enabled)?text_cpu_clock():0;
 int result=kernel_sendmsg(socket,&message,&vector,1,bytes);if(start)atomic64_add(text_cpu_clock()-start,&text_tcp);return result;
}
static void *backend_connect(unsigned short port)
{
 struct socket *socket;struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(port),.sin_addr.s_addr=htonl(INADDR_LOOPBACK)};
 if(sock_create_kern(&init_net,AF_INET,SOCK_STREAM,IPPROTO_TCP,&socket))return NULL;
 if(kernel_connect(socket,(struct sockaddr *)&address,sizeof(address),0)){sock_release(socket);return NULL;}
 tcp_sock_set_nodelay(socket->sk);socket->sk->sk_sndtimeo=30*HZ;return socket;
}
static void socket_close(void *socket){sock_release(socket);}
static int open_text(const void *input,size_t bytes,void *output,size_t capacity)
{struct text_call call={.op=1,.input=input,.bytes=bytes,.output=output,.capacity=capacity};return text_invoke(&call);}
static int event_text(unsigned id,unsigned frame,unsigned value,void *output,size_t capacity)
{struct text_call call={.op=2,.id=id,.frame=frame,.value=value,.output=output,.capacity=capacity};return text_invoke(&call);}
static void drop_text(unsigned id){struct text_call call={.op=3,.id=id};text_invoke(&call);}
static void profile(unsigned op,unsigned long long output[6])
{
 if(op==1){WRITE_ONCE(profile_enabled,false);atomic64_set(&text_cpu,0);atomic64_set(&text_tcp,0);}
 if(op==0)WRITE_ONCE(profile_enabled,false);
 struct text_call call={.op=4,.value=op,.output=output};text_invoke(&call);
 output[4]=atomic64_read(&text_cpu);output[5]=atomic64_read(&text_tcp);if(op==1)WRITE_ONCE(profile_enabled,true);
}
static void complete_request(unsigned long long begin){if(READ_ONCE(profile_enabled))atomic64_add(text_cpu_clock()-begin,&text_cpu);}
static const struct mos_http_ops operations={allocate,release,socket_read,socket_write,backend_connect,socket_close,open_text,event_text,drop_text,profile,text_cpu_clock,complete_request};
static int http_client(void *socket)
{
 mos_http_serve(socket,&operations);sock_release(socket);return 0;
}
static int http_listener(void *socket)
{
 struct socket *listener=socket;
 for(;;){struct socket *client;int status=kernel_accept(listener,&client,0);if(status){msleep(10);continue;}
  tcp_sock_set_nodelay(client->sk);client->sk->sk_sndtimeo=30*HZ;
  /* Match the Linux frontend's inherited CPU1 affinity before the first
   * instruction, rather than scheduling a new task and then migrating it. */
  struct task_struct *task=kthread_create(http_client,client,"modelos/http");
  if(IS_ERR(task))sock_release(client);else{kthread_bind(task,1);wake_up_process(task);}
 }
 return 0;
}
int modelos_text_gateway_start(void)
{
 linear_memory=vmalloc(512UL<<20);table_memory=vmalloc(4UL<<20);text_stack=vmalloc(512UL<<10);
 if(!linear_memory||!table_memory||!text_stack)return -ENOMEM;
 mos_text_set_entropy(entropy_fill);mos_text_set_clock(text_cpu_clock);
 void *asset=memremap(MODELOS_TEXT_ASSET_PHYS,MODELOS_TEXT_ASSET_BYTES,MEMREMAP_WB);if(!asset)return -ENOMEM;
 struct text_call call={.op=0,.input=asset,.bytes=MODELOS_TEXT_ASSET_BYTES};int status=text_invoke(&call);memunmap(asset);if(status)return status;
 struct socket *listener;struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(8000),.sin_addr.s_addr=htonl(INADDR_ANY)};
 status=sock_create_kern(&init_net,AF_INET,SOCK_STREAM,IPPROTO_TCP,&listener);if(status)return status;
 status=kernel_bind(listener,(struct sockaddr_unsized *)&address,sizeof(address));if(!status)status=kernel_listen(listener,128);
 if(status){sock_release(listener);return status;}
 struct task_struct *task=kthread_create(http_listener,listener,"modelos/http-accept");if(IS_ERR(task)){sock_release(listener);return PTR_ERR(task);}
 kthread_bind(task,1);wake_up_process(task);
 pr_info("TEXT_GATEWAY_READY port=8000 cpl=0 mm=none production_tokenizer=0.23.2 no_userspace_tls=1\n");return 0;
}
