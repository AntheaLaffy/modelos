cat > /tmp/modelos-test-prune-20261102/local-reader-hits.json <<'LOCAL_JSON'
[

]
LOCAL_JSON
set -e
cd /workspaces/repository
git fetch origin >/tmp/test-prune-fetch-before-delete.log 2>&1
python3 - <<'PY'
from pathlib import Path
import os,json,hashlib,subprocess as s,gzip,datetime as dt,re
base=Path('/workspaces/build/tests').resolve();store=Path('/tmp/modelos-test-prune-20261102');repo=Path('/tmp/modelos-test-prune-publish-20261102');j=json.loads((store/'dry-run.json').read_text());assert j['controls_pass']
assert base==Path(j['root']) and base==Path('/workspaces/build/tests')
rows=[x for x in j['files'] if x['eligible']];assert len(rows)==35
# Local script literal-reader pass was completed before mutation.
local=json.loads((store/'local-reader-hits.json').read_text());assert not local,local
refs=list(dict.fromkeys(j['refs']+[s.check_output(['git','-C',str(repo),'rev-parse','origin/main'],text=True).strip()]))
pat=store/'delete-patterns.txt';patterns=sorted({x[k] for x in rows for k in ['basename','sha256']});assert pat.read_text().splitlines()==patterns
checks=[]
for cwd,args in [(repo,refs),(Path('/workspaces/repository'),[])]:
 cmd=['git','-c','grep.threads=4','-C',str(cwd),'grep','-a','-i','-q','-F','-f',str(pat),*args,'--'];rc=s.run(cmd).returncode;assert rc==1,('New literal citation; preserve candidates',rc);checks.append({'command':cmd,'exit':rc,'meaning':'No deletion basename or SHA256 appears in this entire tracked snapshot/working tree'})
for c in j['positive_controls']:
 rc=s.run(['git','-c','grep.threads=4','-C',str(repo),'grep','-a','-i','-q','-F','-e',c,*refs,'--']).returncode;assert rc==0,(c,rc)
tracked_paths=[]
for ref in refs:tracked_paths.extend(s.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',ref],text=True).splitlines())
assert not any(x.lower() in p.lower() for x in patterns for p in tracked_paths),'Tracked pathname citation'
# Conservative extra check for compressed text reports; raw blobs are already covered by git grep -a.
compressed=[];seen=set();needle=[x.lower().encode() for x in patterns];tail=max(map(len,needle))-1
for ref in refs:
 for p in s.check_output(['git','-C',str(repo),'ls-tree','-r','--name-only',ref],text=True).splitlines():
  if not p.endswith(('.log.gz','.json.gz','.txt.gz','.sha256.gz')):continue
  oid=s.check_output(['git','-C',str(repo),'rev-parse',ref+':'+p],text=True).strip()
  if oid in seen:continue
  seen.add(oid);proc=s.Popen(['git','-C',str(repo),'cat-file','blob',oid],stdout=s.PIPE);total=0;carry=b''
  with gzip.GzipFile(fileobj=proc.stdout) as f:
   while True:
    chunk=f.read(1024*1024)
    if not chunk:break
    total+=len(chunk);buf=carry+chunk.lower();assert not any(n in buf for n in needle),('Compressed text citation',ref,p);carry=buf[-tail:]
  proc.stdout.close();assert proc.wait()==0;compressed.append({'commit':ref,'path':p,'blob':oid,'decoded_bytes':total})
# Spot-check the three largest full trees and retain final-artifact signatures.
spot=[];protected=[]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for name in ['2026-11-01-064743Z-3324810','2026-11-02-092049Z-3668193','2026-10-31-000518Z-578011']:
 root=base/name/'workspaces';parts=[]
 for sub in ['src','models','build','repository']:
  p=root/sub
  if p.exists():parts.append({'path':str(p),'allocated_bytes':int(s.check_output(['du','-s','-B1',str(p)],text=True).split()[0])})
 for profile in ['modelos-trim-cpu','modelos-trim-cpu-rust','serve/kernel']:
  for rel in ['.config','System.map','vmlinux','arch/x86/boot/bzImage']:
   p=root/'build'/profile/rel
   if p.is_file():protected.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
 spot.append({'tree':name,'subdirectories':parts,'observation':'Most retained bytes are source/model inputs or protected final/measurement artifacts. Fresh acceptance uses a new run directory, not these intermediates.'})
# No active consumer may be using any test sandbox; never unlink a live build.
for p in Path('/proc').iterdir():
 if not p.name.isdigit() or int(p.name)==os.getpid():continue
 try:refs_live=[str((p/'cwd').resolve()),(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')]
 except OSError:continue
 assert not any(str(base)+'/' in x for x in refs_live),('Active test-tree process',p.name)
 try:fds=list((p/'fd').iterdir())
 except OSError:continue
 for fd in fds:
  try:target=str(fd.resolve())
  except OSError:continue
  assert target not in {x['path'] for x in rows},('Open candidate',p.name,target)
# Freeze the allowed deletion list outside Git; publishing it beforehand would itself create citations.
preflight={'dry_run_sha256':sha(store/'dry-run.json'),'refs_at_deletion':refs,'literal_checks':checks,'compressed_text_checks':compressed,'local_reader_literal_matches':local,'spot_checks':spot,'protected_final_artifacts':protected,'authorized_paths':[x['path'] for x in rows]}
(store/'pre-delete-check.json').write_text(json.dumps(preflight,indent=2)+'\n')
for x in rows:
 p=Path(x['path']);assert p.resolve()==p and p.is_relative_to(base) and not p.is_symlink();st=p.stat();assert (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_nlink)==(x['dev'],x['ino'],x['size'],x['mtime_ns'],1);assert sha(p)==x['sha256'];assert p.name.endswith('.cmd') and not p.name.endswith('.o.cmd')
 with p.open('rb') as f:assert f.read(4)!=b'\x7fELF'
# All checks complete before the first deletion.
fs0=os.statvfs(base);before=fs0.f_bavail*fs0.f_frsize
for x in rows:Path(x['path']).unlink()
for x in rows:assert not Path(x['path']).exists()
for x in protected:assert Path(x['path']).is_file() and sha(Path(x['path']))==x['sha256']
fs1=os.statvfs(base);after=fs1.f_bavail*fs1.f_frsize
receipt={'recorded_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'root':str(base),'removed_files':len(rows),'removed_logical_bytes':sum(x['size'] for x in rows),'removed_allocated_bytes':sum(x['allocated'] for x in rows),'shared_filesystem_available_before':before,'shared_filesystem_available_after':after,'attribution':'Only removed inode allocated blocks are attributed to test lane; shared free-space changes may include the audit owner','target_total_free_bytes':40*1024**3,'test_share_status':'All permitted compiler candidates exhausted; protected/cited files prevent a 20 GiB split. No other owner tree touched.','protected_final_hashes_match':True,'removed':rows}
(store/'deletion.json').write_text(json.dumps(receipt,indent=2)+'\n');print('DELETED',len(rows),'files;',receipt['removed_logical_bytes'],'logical bytes;',receipt['removed_allocated_bytes'],'allocated bytes; protected',len(protected),'final hashes unchanged; compressed text blobs',len(compressed))
PY
