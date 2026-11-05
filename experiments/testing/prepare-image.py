#!/usr/bin/env python3
"""Raise a frozen native image's CPU limit in a private output tree only."""
import argparse,json,os,shutil,subprocess,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.output.resolve();root.mkdir(parents=True,exist_ok=True)
 assert root.is_relative_to('/workspaces/hw'),'This bootstrap build belongs in the hw lane area'
 result=dict(pass_=False,start=time.time(),source=str(a.image.resolve()),nr_cpus=20)
 try:
  for name in a.image.iterdir():
   if name.name=='native'or name.name.startswith(('run-','linux-run-')):continue
   target=root/name.name
   if not target.exists():target.symlink_to(name.resolve(),target_is_directory=name.is_dir())
  out=root/'native';source=(a.image/'linux').resolve()
  if not out.exists():shutil.copytree(a.image/'native',out,symlinks=True)
  (out/'Makefile').write_text(f'export KBUILD_OUTPUT = {out}\ninclude {source}/Makefile\n')
  subprocess.run([str(source/'scripts/config'),'--file',str(out/'.config'),'--set-val','NR_CPUS','20'],check=True)
  tc='/workspaces/serve/toolchain';lib=f'{tc}/usr/lib/x86_64-linux-gnu'
  env=dict(os.environ,PATH=f'{tc}/usr/lib/llvm-19/bin:{tc}/usr/bin:/usr/local/cargo/bin:/usr/bin:/bin',LD_LIBRARY_PATH=lib,HOSTCFLAGS=f'-I{tc}/usr/include',HOSTLDFLAGS=f'-L{lib}',C_INCLUDE_PATH=f'{tc}/usr/include:{tc}/usr/include/x86_64-linux-gnu',LIBRARY_PATH=lib,TMPDIR=str(root),BISON_PKGDATADIR='/workspaces/build/core-strata/root/usr/share/bison')
  subprocess.run(['make','-C',str(source),'O='+str(out),'LLVM=1','olddefconfig'],env=env,check=True)
  assert 'CONFIG_NR_CPUS=20\n'in(out/'.config').read_text()
  nv='/workspaces/src/nvidia-modelos';flags=subprocess.check_output(['sh',nv+'/kernel-open/conftest.sh','clang','x86_64',str(source),str(out),'build_cflags'],env=env,text=True).strip()+f' -I{out}/drivers/modelos-nvidia -I{nv}/kernel-open'
  subprocess.run(['make','-C',str(source),'O='+str(out),'LLVM=1','-j4','IGNORE_CC_MISMATCH=1','NV_CFLAGS_FROM_CONFTEST='+flags,'bzImage','vmlinux'],env=env,check=True)
  (root/'bzImage').unlink(missing_ok=True);shutil.copyfile(out/'arch/x86/boot/bzImage',root/'bzImage')
  result.update(pass_=True,kernel=str(root/'bzImage'))
 except BaseException as e:result['error']=repr(e)
 finally:result['end']=time.time();(root/'build-done.json').write_text(json.dumps(result,indent=2)+'\n')
 return 0 if result['pass_']else 1
if __name__=='__main__':raise SystemExit(main())
