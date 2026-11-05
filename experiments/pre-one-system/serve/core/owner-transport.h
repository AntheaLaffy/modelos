/* SPDX-License-Identifier: MIT */
/* The existing TCP protocol and Rust objects on one CPL-0 owner. No receiver
 * kthread hands an admitted Request to a different execution context. */
#define OWNER_SLOTS ARRAY_SIZE(connections)
struct owner_connection {
 struct socket *sock;u64 session;unsigned have,need,count,live;
 bool active,persistent,lost;u32 ids[OWNER_SLOTS];
 struct mos_handle handles[OWNER_SLOTS];bool alive[OWNER_SLOTS];
 unsigned char input[OWNER_SLOTS*(12+MAX_PROMPT*4)+16];
};
static struct owner_connection owner_connections[2*OWNER_SLOTS+8];
static struct mos_event owner_events[OWNER_SLOTS];
static struct mos_submission owner_submissions[OWNER_SLOTS];
static void owner_close(struct owner_connection *c)
{kernel_sock_shutdown(c->sock,SHUT_RD);sock_release(c->sock);memset(c,0,sizeof(*c));}
static void owner_cancel(struct owner_connection *c)
{for(unsigned i=0;i<c->count;i++)if(c->alive[i])mos_cancel(c->session,c->handles[i]);c->lost=true;}
static int owner_control(struct owner_connection *c,const struct wire_header *h)
{
 u32 op=le32_to_cpu(h->op),id=le32_to_cpu(h->id),arg=le32_to_cpu(h->arg);
 if(op==3){send_stats(c->sock,id);return 1;}
 if(op==10){int ret=mos_prefix_flush();frame(c->sock,ret?19:17,id,ret?-ret:0);return 1;}
 if(op==4){int ret=mos_stop();frame(c->sock,ret?19:17,id,ret?-ret:0);return ret?1:2;}
 if(op==7||op==8){
  u64 data[16]={};int ret=-EOPNOTSUPP;
  if(mos_engine_profile&&arg<=1){
   if(op==8){profile_enabled=false;ret=mos_engine_profile(arg,NULL);if(!ret&&arg){atomic64_set(&profile_core_ns,0);atomic64_set(&profile_tcp_ns,0);atomic64_set(&profile_net_ns,0);profile_enabled=true;}}
   else{ret=mos_engine_profile(2,data);data[10]=atomic64_read(&profile_core_ns);data[11]=atomic64_read(&profile_tcp_ns);data[12]=atomic64_read(&profile_net_ns);data[13]=READ_ONCE(profile_net_available);}
  }
  if(ret)frame(c->sock,19,id,-ret);
  else if(op==8)frame(c->sock,17,id,0);
  else{for(unsigned i=0;i<ARRAY_SIZE(data);i++)data[i]=cpu_to_le64(data[i]);if(!frame(c->sock,18,id,ARRAY_SIZE(data)))send_bytes(c->sock,data,sizeof(data));}
  return 1;
 }
 return 0;
}
static int owner_tcp_loop(void)
{
 struct sockaddr_in address={.sin_family=AF_INET,.sin_port=htons(7373),.sin_addr.s_addr=htonl(INADDR_ANY)};
 struct socket *listener;int ret=sock_create_kern(&init_net,AF_INET,SOCK_STREAM,IPPROTO_TCP,&listener);
 if(ret)return ret;ret=kernel_bind(listener,(struct sockaddr_unsized *)&address,sizeof(address));
 if(!ret)ret=kernel_listen(listener,OWNER_SLOTS);if(ret){sock_release(listener);return ret;}
 pr_info("SERVE_READY port=7373 owner_tcp=1 cpl=0 mm=none receiver_handoff=0\n");
 while(!kthread_should_stop()){
  struct socket *accepted=NULL;bool active=false;
  /* Drain arrivals before advancing the GPU. The threaded control already
   * accepts independently of GPU completion. */
  while(!(ret=kernel_accept(listener,&accepted,O_NONBLOCK))){
   unsigned i=0;while(i<ARRAY_SIZE(owner_connections)&&owner_connections[i].sock)i++;
   if(i==ARRAY_SIZE(owner_connections)||next_session==U64_MAX)sock_release(accepted);
   else{struct owner_connection *c=owner_connections+i;memset(c,0,sizeof(*c));c->sock=accepted;c->need=16;c->session=++next_session;accepted->sk->sk_sndtimeo=10*HZ;tcp_sock_set_nodelay(accepted->sk);}
  }
  for(unsigned i=0;i<ARRAY_SIZE(owner_connections);i++){
   struct owner_connection *c=owner_connections+i;if(!c->sock)continue;
   active|=c->active;
   if(c->lost)continue;
   if(skb_queue_empty_lockless(&c->sock->sk->sk_receive_queue)&&!(READ_ONCE(c->sock->sk->sk_shutdown)&RCV_SHUTDOWN))continue;
   struct msghdr msg={};struct kvec vec={.iov_base=c->input+c->have,.iov_len=c->need-c->have};
   u64 tcp_start=profile_tcp_start();int got=kernel_recvmsg(c->sock,&msg,&vec,1,vec.iov_len,MSG_DONTWAIT);profile_tcp_end(tcp_start);
   if(got<=0){if(got==-EAGAIN||got==-EWOULDBLOCK||got==-EINTR)continue;if(c->active)owner_cancel(c);else owner_close(c);continue;}
   c->have+=got;if(c->have<c->need)continue;
   struct wire_header *h=(void *)c->input;u32 op=le32_to_cpu(h->op),id=le32_to_cpu(h->id),arg=le32_to_cpu(h->arg);
   if(le32_to_cpu(h->magic)!=MAGIC){if(c->active)owner_cancel(c);else owner_close(c);continue;}
   if(c->active){if(op==2)for(unsigned j=0;j<c->count;j++)if(c->alive[j]&&c->ids[j]==id)mos_cancel(c->session,c->handles[j]);c->have=0;continue;}
   if(op==5){c->persistent=true;frame(c->sock,17,id,0);c->have=0;continue;}
   ret=owner_control(c,h);if(ret){owner_close(c);if(ret==2){sock_release(listener);return 0;}continue;}
   unsigned count=op==9?arg:1,bytes=op==9?id:arg*4+4;
   if((op!=1&&op!=9)||(op==1&&(!arg||arg>MAX_PROMPT))||!count||count>OWNER_SLOTS||(!c->persistent&&op==9)||bytes>sizeof(c->input)-16||bytes<(op==9?count*16:8)||(bytes&3)){frame(c->sock,19,id,EINVAL);owner_close(c);continue;}
   if(c->need==16){c->need=16+bytes;continue;}
   u32 *body=(void *)(c->input+16);unsigned offset=0;bool valid=true;
   for(unsigned j=0;j<count;j++){
    unsigned request=id,tokens=arg,budget;
    if(op==9){if(offset+3>bytes/4){valid=false;break;}request=le32_to_cpu(body[offset++]);tokens=le32_to_cpu(body[offset++]);}
    budget=le32_to_cpu(body[offset++]);
    if(!request||!tokens||tokens>MAX_PROMPT||tokens>bytes/4-offset){valid=false;break;}
    for(unsigned t=0;t<tokens;t++)body[offset+t]=le32_to_cpu(body[offset+t]);
    owner_submissions[j]=(struct mos_submission){.prompt=body+offset,.id=request,.count=tokens,.budget=budget};offset+=tokens;c->ids[j]=request;
   }
   if(!valid||offset!=bytes/4)ret=-EINVAL;else ret=mos_admit_batch(c->session,count,owner_submissions,ktime_get_ns(),c->handles);
   if(ret){frame(c->sock,19,id,-ret);owner_close(c);continue;}
   c->count=c->live=count;c->active=true;c->have=0;c->need=16;for(unsigned j=0;j<count;j++)c->alive[j]=true;active=true;
  }
  if(!active){cond_resched();continue;}
  int count=mos_advance(owner_events);if(count<0){pr_err("Owner Instance failed; arenas quarantined\n");for(unsigned i=0;i<ARRAY_SIZE(owner_connections);i++)if(owner_connections[i].sock){frame(owner_connections[i].sock,19,0,EIO);owner_close(owner_connections+i);}sock_release(listener);return count;}
  for(int i=0;i<count;i++){
   struct mos_event *e=owner_events+i;struct owner_connection *c=NULL;unsigned slot=0;
   for(unsigned j=0;j<ARRAY_SIZE(owner_connections);j++)if(owner_connections[j].active&&owner_connections[j].session==e->session){c=owner_connections+j;break;}
   if(!c)return -ENOENT;while(slot<c->count&&(!c->alive[slot]||c->ids[slot]!=e->request))slot++;if(slot==c->count)return -ENOENT;
   if(e->cancelled){frame(c->sock,17,e->request,1);ret=mos_ack(c->session,e->handle,ktime_get_ns());}
   else{ret=frame(c->sock,16,e->request,e->token);if(ret){owner_cancel(c);continue;}ret=mos_ack(c->session,e->handle,ktime_get_ns());if(!ret&&e->terminal){frame(c->sock,17,e->request,0);ret=mos_ack(c->session,e->handle,ktime_get_ns());}}
   if(ret)return ret;
   if(e->cancelled||e->terminal){c->alive[slot]=false;if(!--c->live){c->active=false;if(c->lost||!c->persistent)owner_close(c);}}
  }
 }
 sock_release(listener);return 0;
}
