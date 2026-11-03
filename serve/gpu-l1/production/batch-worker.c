/* SPDX-License-Identifier: MIT */
/* Same transport ownership and completion protocol; deliver every Rust event. */
bool mos_engine_ready(void);
int modelos_serve_worker(unsigned int cpu) {
 unsigned short cs;asm volatile("mov %%cs,%0":"=r"(cs));
 if((cs&3)||current->mm||current->active_mm!=&init_mm||cpu>=4)return -EINVAL;
 pr_info("SERVE_WORKER cpu=%u cpl=%u mm=none object_owner=%u\n",cpu,cs&3,cpu==0);
 while(!kthread_should_stop()) {
  struct mos_event events[PRODUCTION_BATCH];struct connection *c;int n;
  wait_event_interruptible(work_wait,(cpu==0&&atomic_read(&pending))||kthread_should_stop());
  if(cpu||kthread_should_stop())continue;
  /* The witnessed prefill ABI is a full contiguous cohort, not continuous
   * batching. Leave admission unlocked while all cohort members arrive. */
  if(!mos_engine_ready()){usleep_range(100,200);continue;}
  mutex_lock(&core_lock);n=mos_advance(events);mutex_unlock(&core_lock);
  if(n<0){pr_err("Instance failed; arenas quarantined\n");
   for(unsigned i=0;i<ARRAY_SIZE(connections);i++){mutex_lock(&core_lock);c=connections[i];connections[i]=NULL;mutex_unlock(&core_lock);
    if(c){frame(c->sock,19,c->id,EIO);frame(c->sock,17,c->id,2);kernel_sock_shutdown(c->sock,SHUT_RD);complete(&c->finished);}}
   atomic_set(&pending,0);continue;}
  for(int i=0;i<n;i++){
   struct mos_event *e=&events[i];int ret;
   mutex_lock(&core_lock);c=connections[e->handle.slot];mutex_unlock(&core_lock);if(!c)continue;
   if(e->cancelled){finished(c,1);continue;}
   ret=frame(c->sock,16,c->id,e->token);
   mutex_lock(&core_lock);
   if(ret)mos_cancel(c->session,c->handle);else ret=mos_ack(c->session,c->handle,ktime_get_ns());
   mutex_unlock(&core_lock);if(!ret&&e->terminal)finished(c,0);
  }
  cond_resched();
 }
 return 0;
}
