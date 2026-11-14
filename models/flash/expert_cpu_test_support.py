"""Compile the actual CPU admission body with the actual Models Rust ABI."""
import json
from pathlib import Path
import subprocess
from tools.paths import paths


def check(directory,library,source):
    root=Path(__file__).resolve().parents[2];directory=Path(directory)
    raw=directory/'expert-cpu-source.bin';raw.write_bytes(source)
    unit=directory/'expert-cpu.cpp'
    unit.write_text(r'''
#include "serve/core/strata-cpu.cpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" {
typedef mos_u32 u32;typedef mos_u64 u64;
#include "serve/offload/residency.h"
#include "models/flash/expert.h"
}
int main(int argc,char **argv) {
 if(argc!=2)return 2;
 FILE *file=fopen(argv[1],"rb");if(!file)return 3;
 fseek(file,0,SEEK_END);size_t bytes=ftell(file);rewind(file);
 std::vector<unsigned long long> raw((bytes+7)/8);
 if(fread(raw.data(),1,bytes,file)!=bytes)return 4;fclose(file);
 const auto original=raw;
 mos_flash_expert_source source={};
 if(mos_model_flash_expert_source(raw.data(),bytes,&source))return 5;
 std::vector<mos_strata_expert_format> formats(source.image.layers);
 alignas(64) unsigned char scratch[16384]={};
 auto rejects=[&]() {
  unsigned bad=0;
  for(unsigned n=0;n<source.image.layers;n++)for(unsigned nt: {1U,2U,8U}) {
   const auto &f=source.image.formats[n];
   mos_strata_expert_workspace w={scratch,scratch+4096,(float *)(scratch+12288),
     (f.act_bytes+63)&~63ULL,(f.hidden_bytes+63)&~63ULL,4ULL*f.n_ff};
   if(mos_strata_iq_valid(&f,scratch,nt,&w))bad++;
  }
  return bad;
 };
 unsigned before=rejects();
 if(mos_model_flash_expert_cpu_bind(&source,formats.data(),formats.size()*sizeof(formats[0]),mos_strata_iq_hidden_bytes))return 6;
 unsigned after=rejects(),q2=0;
 for(unsigned n=0;n<formats.size();n++) {
  auto expected=((const mos_strata_expert_format *)((const unsigned char *)raw.data()+64))[n];
  if(expected.down_type==42)q2++;
  expected.hidden_bytes=mos_strata_iq_hidden_bytes(expected.down_type,expected.n_ff);
  if(memcmp(&expected,&formats[n],sizeof(expected)))return 7;
 }
 if(raw!=original||source.image.formats!=formats.data())return 8;
 printf("{\"formats\":%zu,\"token_counts\":3,\"q2_formats\":%u,\"rejected_before\":%u,\"rejected_after\":%u,\"immutable_source_unchanged\":true}\n",formats.size(),q2,before,after);
 return after?9:0;
}
''')
    includes=[root,paths['offload_source']/'include',paths['offload_source']/'third_party/ggml',
              paths['llama_source']/'ggml/include',paths['llama_source']/'ggml/src',paths['llama_source']/'ggml/src/ggml-cpu']
    exe=directory/'expert-cpu'
    subprocess.run(['g++','-std=c++20','-O2','-mavx2','-mfma','-mf16c','-mbmi2',
                    '-ffunction-sections','-fdata-sections','-Wl,--gc-sections',
                    *('-I'+str(p) for p in includes),str(unit),str(library),
                    '-Wl,-rpath,'+str(Path(library).parent),'-o',str(exe)],check=True)
    return json.loads(subprocess.check_output([str(exe),str(raw)],text=True))
