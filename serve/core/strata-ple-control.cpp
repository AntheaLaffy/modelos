// SPDX-License-Identifier: MIT
// Same-object Linux component control; all arithmetic is production Strata.
#include "strata-ple.h"
#include <cstdio>
#include <cstring>
int main(int argc,char **argv){
 if(argc!=4)return 2;
 FILE *input=std::fopen(argv[2],"rb"),*output=std::fopen(argv[3],"wb");
 if(!input || !output)return 3;
 if(!std::strcmp(argv[1],"rows")){
  int tokens[8],prev[2]={-1,-1};mos_u32 rows[128];
  if(std::fread(tokens,sizeof(tokens),1,input)!=1 || mos_strata_ple_rows(tokens,prev,8,rows))return 4;
  if(std::fwrite(rows,sizeof(rows),1,output)!=1)return 5;
 }else if(!std::strcmp(argv[1],"decode")){
  unsigned char raw[90];float values[160];
  for(unsigned i=0;i<128;i++){
   if(std::fread(raw,90,1,input)!=1)return 6;
   mos_strata_ple_decode_iq4(raw,values);
   if(std::fwrite(values,sizeof(values),1,output)!=1)return 7;
  }
 }else return 8;
 std::fclose(input);return std::fclose(output)?9:0;
}
