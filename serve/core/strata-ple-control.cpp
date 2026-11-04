// SPDX-License-Identifier: MIT
// Same-object Linux component control; all arithmetic is production Strata.
#include "strata-ple.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
int main(int argc,char **argv){
 if(argc!=5)return 2;
 unsigned count=std::atoi(argv[4]);if(!count || count>8)return 2;
 FILE *input=std::fopen(argv[2],"rb"),*output=std::fopen(argv[3],"wb");
 if(!input || !output)return 3;
 if(!std::strcmp(argv[1],"rows")){
  int tokens[8],prev[2];mos_u32 rows[128];
  if(std::fread(prev,sizeof(prev),1,input)!=1 || std::fread(tokens,count*4,1,input)!=1 || mos_strata_ple_rows(tokens,prev,count,rows))return 4;
  if(std::fwrite(rows,count*16*4,1,output)!=1)return 5;
 }else if(!std::strcmp(argv[1],"decode")){
  unsigned char raw[90];float values[160];
  for(unsigned i=0;i<count*16;i++){
   if(std::fread(raw,90,1,input)!=1)return 6;
   mos_strata_ple_decode_iq4(raw,values);
   if(std::fwrite(values,sizeof(values),1,output)!=1)return 7;
  }
 }else if(!std::strcmp(argv[1],"stage")){
  unsigned max_t;mos_u64 position,shape[9];int token;
  if(std::fread(&max_t,4,1,input)!=1 || std::fread(&position,8,1,input)!=1 || std::fread(shape,sizeof(shape),1,input)!=1 || std::fread(&token,4,1,input)!=1)return 8;
  if(!max_t || max_t>8 || shape[0]>128 || shape[1]>128 || shape[4]>128)return 8;
  std::vector<int> positions(max_t*(shape[0]+shape[1]+shape[4]),0x5a5a5a5a);
  int tokens[8],steps[32];std::memset(tokens,0x5a,sizeof(tokens));std::memset(steps,0x5a,sizeof(steps));
  if(mos_strata_token_stage(tokens,steps,positions.data(),max_t,token,position,shape))return 8;
  if(std::fwrite(tokens,4,1,output)!=1 || std::fwrite(steps,16,1,output)!=1 || std::fwrite(positions.data(),positions.size()*4,1,output)!=1)return 8;
 }else return 8;
 std::fclose(input);return std::fclose(output)?9:0;
}
