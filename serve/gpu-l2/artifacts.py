"""Lossless storage for large owned native ELF evidence; logical hashes persist."""
import contextlib,gzip,hashlib,json,shutil,tempfile
from pathlib import Path

def digest(path,compressed=False):
 h=hashlib.sha256()
 with (gzip.open(path,'rb') if compressed else Path(path).open('rb')) as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def store(source,target,expected,compress=False):
 source=Path(source);target=Path(target)
 if digest(source)!=expected:raise ValueError("source evidence hash mismatch")
 if compress:
  output=target.with_name(target.name+'.gz');temp=output.with_name(output.name+'.tmp')
  if output.exists():
   if digest(output,True)!=expected:raise ValueError('existing encoded evidence differs')
   return dict(file=output.name,bytes=output.stat().st_size,sha256=digest(output),compression='gzip',logical_sha256=expected)
  with source.open('rb') as inp,temp.open('wb') as raw:
   with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6) as out:shutil.copyfileobj(inp,out,1024*1024)
  if digest(temp,True)!=expected:raise ValueError('compressed evidence failed round-trip hash')
  temp.replace(output)
 else:
  output=target
  if output.exists():
   if digest(output)!=expected:raise ValueError('existing evidence differs')
  else:shutil.copyfile(source,output)
  if digest(output)!=expected:raise ValueError('stored evidence hash mismatch')
 return dict(file=output.name,bytes=output.stat().st_size,sha256=digest(output),compression='gzip' if compress else 'none',logical_sha256=expected)

@contextlib.contextmanager
def materialize(path):
 path=Path(path)
 expected=json.loads((path.parent/'measurement.json').read_text())['artifacts'][path.name]['sha256']
 if path.is_file():
  if digest(path)!=expected:raise ValueError('raw evidence hash mismatch')
  yield path;return
 source=path.with_name(path.name+'.gz')
 if not source.is_file():raise FileNotFoundError(path)
 with tempfile.TemporaryDirectory(prefix='modelos-l2-elf-') as temp:
  target=Path(temp)/path.name
  with gzip.open(source,'rb') as inp,target.open('wb') as out:shutil.copyfileobj(inp,out,1024*1024)
  if digest(target)!=expected:raise ValueError('decoded evidence hash mismatch')
  yield target

def pack_owned(root):
 root=Path(root).resolve()
 if root!=Path('/workspaces/traces/l2/native'):raise ValueError('not the owned native archive')
 saved=0
 for manifest in sorted(root.glob('*/measurement.json')):
  archive=manifest.parent
  if not archive.resolve().is_relative_to(root):raise ValueError('archive escapes owned root')
  m=json.loads(manifest.read_text());storage={}
  for name in ('vmlinux','nvidia-core.o'):
   src=archive/name;expected=m['artifacts'][name]['sha256']
   if src.is_symlink():raise ValueError('unexpected evidence symlink')
   if src.is_file():
    info=store(src,src,expected,True);size=src.stat().st_size
    if digest(archive/info['file'],True)!=expected:raise ValueError('encoded evidence hash mismatch')
    src.unlink();saved+=size-info['bytes']
   else:
    gz=src.with_name(src.name+'.gz')
    if digest(gz,True)!=expected:raise ValueError('encoded evidence hash mismatch')
    info=dict(file=gz.name,bytes=gz.stat().st_size,sha256=digest(gz),compression='gzip',logical_sha256=expected)
   storage[name]=info
  (archive/'storage.json').write_text(json.dumps(storage,indent=2)+'\n')
  print('PACKED',archive.name,'saved_total',saved,flush=True)
 print('PACK_COMPLETE saved_bytes='+str(saved),flush=True)
if __name__=='__main__':
 import sys
 pack_owned(sys.argv[1])
