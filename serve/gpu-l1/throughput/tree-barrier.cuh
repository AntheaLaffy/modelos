// SPDX-License-Identifier: MIT
// CTA barriers publish each CTA's writes; acq_rel group/global arrivals collect
// those release sequences; the epoch release publishes them to every CTA.
D void sync(){
 __syncthreads();
 if(!threadIdx.x){
  unsigned epoch;asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(epoch):"l"(grid_queue+81):"memory");
  unsigned group=blockIdx.x/16,count=min(16U,gridDim.x-group*16),groups=(gridDim.x+15)/16,previous;
  unsigned *arrival=grid_queue+128+group*32;
  asm volatile("atom.add.acq_rel.gpu.u32 %0,[%1],1;":"=r"(previous):"l"(arrival):"memory");
  if(previous==count-1){
   atomicExch(arrival,0);unsigned last;
   asm volatile("atom.add.acq_rel.gpu.u32 %0,[%1],1;":"=r"(last):"l"(grid_queue+82):"memory");
   if(last==groups-1){atomicExch(grid_queue+82,0);asm volatile("st.release.gpu.global.u32 [%0],%1;"::"l"(grid_queue+81),"r"(epoch+1):"memory");}
  }
  unsigned observed;do{asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(observed):"l"(grid_queue+81):"memory");}while(observed==epoch);
 }
 __syncthreads();
}
D void sync_bootstrap(){
 if(!lane()){grid_queue[81]=grid_queue[82]=0;for(unsigned g=0;g<(gridDim.x+15)/16;g++)grid_queue[128+g*32]=0;}
 auto *bar=(volatile cooperative_groups::details::barrier_t *)(grid_queue+80);
 unsigned ticket=cooperative_groups::details::sync_grids_arrive(bar);cooperative_groups::details::sync_grids_wait(ticket,bar);
}
