/* SPDX-License-Identifier: MIT */
/* The identical production text and HTTP component in the stock-Linux control. */
#define _GNU_SOURCE
#include "bridge.h"
#include "http-service.h"
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
static pthread_mutex_t text_lock=PTHREAD_MUTEX_INITIALIZER;
static int profile_enabled;
static unsigned long long text_cpu,text_tcp;
static unsigned long long cpu_clock(void){struct timespec time;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&time);return (unsigned long long)time.tv_sec*1000000000+time.tv_nsec;}
static int entropy_fill(unsigned char *destination,size_t bytes)
{while(bytes){ssize_t n=getrandom(destination,bytes,0);if(n<0){if(errno==EINTR)continue;return -1;}destination+=n;bytes-=n;}return 0;}
static void pin_text(void){cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(1,&cpus);pthread_setaffinity_np(pthread_self(),sizeof(cpus),&cpus);}
static int socket_read(void *socket,void *data,size_t bytes)
{unsigned long long start=__atomic_load_n(&profile_enabled,__ATOMIC_RELAXED)?cpu_clock():0;int result=recv((intptr_t)socket-1,data,bytes,0);if(start)__atomic_fetch_add(&text_tcp,cpu_clock()-start,__ATOMIC_RELAXED);return result;}
static int socket_write(void *socket,const void *data,size_t bytes)
{unsigned long long start=__atomic_load_n(&profile_enabled,__ATOMIC_RELAXED)?cpu_clock():0;int result=send((intptr_t)socket-1,data,bytes,MSG_NOSIGNAL);if(start)__atomic_fetch_add(&text_tcp,cpu_clock()-start,__ATOMIC_RELAXED);return result;}
static void *backend_connect(unsigned short port)
{
 int fd=socket(AF_INET,SOCK_STREAM,0),one=1;if(fd<0)return NULL;
 struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(port),.sin_addr.s_addr=htonl(INADDR_LOOPBACK)};
 setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));if(connect(fd,(void *)&address,sizeof(address))){close(fd);return NULL;}return(void *)(intptr_t)(fd+1);
}
static void socket_close(void *socket){close((intptr_t)socket-1);}
static int open_text(const void *input,size_t bytes,void *output,size_t capacity)
{pthread_mutex_lock(&text_lock);int result=mos_text_http_open(input,bytes,output,capacity);pthread_mutex_unlock(&text_lock);return result;}
static int event_text(unsigned id,unsigned op,unsigned value,void *output,size_t capacity)
{pthread_mutex_lock(&text_lock);int result=mos_text_http_event(id,op,value,output,capacity);pthread_mutex_unlock(&text_lock);return result;}
static void drop_text(unsigned id){pthread_mutex_lock(&text_lock);mos_text_http_drop(id);pthread_mutex_unlock(&text_lock);}
static void profile(unsigned op,unsigned long long output[6])
{
 if(op==1){__atomic_store_n(&profile_enabled,0,__ATOMIC_RELAXED);__atomic_store_n(&text_cpu,0,__ATOMIC_RELAXED);__atomic_store_n(&text_tcp,0,__ATOMIC_RELAXED);}
 if(op==0)__atomic_store_n(&profile_enabled,0,__ATOMIC_RELAXED);
 pthread_mutex_lock(&text_lock);mos_text_profile(op,output);pthread_mutex_unlock(&text_lock);
 output[4]=__atomic_load_n(&text_cpu,__ATOMIC_RELAXED);output[5]=__atomic_load_n(&text_tcp,__ATOMIC_RELAXED);if(op==1)__atomic_store_n(&profile_enabled,1,__ATOMIC_RELAXED);
}
static void complete_request(unsigned long long begin){if(__atomic_load_n(&profile_enabled,__ATOMIC_RELAXED))__atomic_fetch_add(&text_cpu,cpu_clock()-begin,__ATOMIC_RELAXED);}
static const struct mos_http_ops operations={malloc,free,socket_read,socket_write,backend_connect,socket_close,open_text,event_text,drop_text,profile,cpu_clock,complete_request};
#define HTTP_WORKERS 64
#define HTTP_PENDING 128
static pthread_mutex_t http_queue_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t http_available=PTHREAD_COND_INITIALIZER;
static void *http_queue[HTTP_PENDING];
static unsigned http_head,http_tail,http_count;
static void *http_worker(void *unused)
{
 pin_text();
 for(;;){
  pthread_mutex_lock(&http_queue_lock);
  while(!http_count)pthread_cond_wait(&http_available,&http_queue_lock);
  void *client=http_queue[http_head];http_head=(http_head+1)%HTTP_PENDING;http_count--;
  pthread_mutex_unlock(&http_queue_lock);
  mos_http_serve(client,&operations);socket_close(client);
 }
 return NULL;
}
static void *http_listener(void *opaque)
{
 pin_text();int listener=(intptr_t)opaque;
 for(;;){int fd=accept(listener,NULL,NULL);if(fd<0){if(errno==EINTR)continue;break;}
  int one=1,busy=50;setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one));setsockopt(fd,SOL_SOCKET,SO_BUSY_POLL,&busy,sizeof(busy));
  pthread_mutex_lock(&http_queue_lock);
  if(http_count==HTTP_PENDING){pthread_mutex_unlock(&http_queue_lock);close(fd);continue;}
  http_queue[http_tail]=(void *)(intptr_t)(fd+1);http_tail=(http_tail+1)%HTTP_PENDING;http_count++;
  pthread_cond_signal(&http_available);pthread_mutex_unlock(&http_queue_lock);
 }
 return NULL;
}
int modelos_linux_text_start(const char *asset)
{
 FILE *file=fopen(asset,"rb");if(!file)return -errno;if(fseek(file,0,SEEK_END)){fclose(file);return -EIO;}long bytes=ftell(file);rewind(file);
 void *json=malloc(bytes);if(!json){fclose(file);return -ENOMEM;}if(fread(json,1,bytes,file)!=(size_t)bytes){free(json);fclose(file);return -EIO;}fclose(file);
 mos_text_set_entropy(entropy_fill);mos_text_set_clock(cpu_clock);int result=mos_text_init(json,bytes,128);free(json);if(result)return result;
 int listener=socket(AF_INET,SOCK_STREAM,0),one=1;setsockopt(listener,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
 struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(8001),.sin_addr.s_addr=htonl(INADDR_ANY)};
 if(bind(listener,(void *)&address,sizeof(address))||listen(listener,128)){result=-errno;close(listener);return result;}
 for(unsigned i=0;i<HTTP_WORKERS;i++){
  pthread_t worker;if(pthread_create(&worker,NULL,http_worker,NULL)){close(listener);return -EIO;}pthread_detach(worker);
 }
 pthread_t thread;if(pthread_create(&thread,NULL,http_listener,(void *)(intptr_t)listener)){close(listener);return -EIO;}pthread_detach(thread);
 printf("TEXT_GATEWAY_READY port=8001 linux_control=1 production_tokenizer=0.23.2 pinned_cpu=1\n");fflush(stdout);return 0;
}
