#!/usr/bin/env python3
import os,sys,json,hashlib,subprocess as sp,collections,datetime as dt,re,gzip
from pathlib import Path
BASE=Path('/workspaces/build/tests');REPO=Path('/tmp/modelos-test-prune-publish-20261102');STORE=Path('/tmp/modelos-test-prune-20261102')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def kind(n,inside=False):
 if n.endswith('.o'):return 'objects'
 if n.endswith('.a'):return 'archives'
 if n.startswith('.') and n.endswith('.cmd'):return 'commands'
 if n.endswith('.d'):return 'dependencies'
 if n.endswith(('.mod','.mod.c')):return 'modules'
 if n.endswith('.s'):return 'assembly'
 if inside and n.endswith(('.rmeta','.rlib','.dwo','.dwp')):return 'rust_debug_metadata'
 if inside and n.startswith('llvmcache-'):return 'lto_cache'
 if inside and n.endswith(('.nm-sort','.symtypes','.symversions')):return 'symbol_temporary'
 if inside and n.endswith(('.S','.c','.h','.rs','.lds')):return 'generated_source_preserved'
 if inside and n.endswith('.cmd'):return 'config_command_preserved'
 if inside and n.startswith('.tmp_'):return 'linker_temporary'
 if n.endswith(('.bc','.ll','.su','.gcno','.gcda')):return 'other_compiler_output'
def stats(rows):
 out={k:{'files':0,'logical_bytes':0,'allocated_bytes':0} for k in ['objects','archives','commands','dependencies','modules','assembly','other_compiler_output','rust_debug_metadata','lto_cache','symbol_temporary','generated_source_preserved','config_command_preserved','linker_temporary']}
 for x in rows:
  a=out[x['type']];a['files']+=1;a['logical_bytes']+=x['size'];a['allocated_bytes']+=x['allocated']
 return out
if sys.argv[1]=='dry-run':
 rows=[];protected=[]
 cachepath=STORE/'hashed-inventory.json';cache={x['path']:x for x in json.loads(cachepath.read_text())} if cachepath.exists() else {}
 for folder,dirs,files in os.walk(BASE,followlinks=False):
  dirs[:]=[d for d in dirs if not (Path(folder)/d).is_symlink()]
  for n in files:
   p=Path(folder)/n
   if p.is_symlink():continue
   st=p.stat();rel=p.relative_to(BASE);inside='workspaces/build/' in rel.as_posix();k=kind(n,inside)
   if not k:continue
   old=cache.get(str(p),{});digest=old['sha256'] if all(old.get(k)==v for k,v in [('size',st.st_size),('mtime_ns',st.st_mtime_ns),('dev',st.st_dev),('ino',st.st_ino)]) else sha(p)
   row={'path':str(p),'basename':n,'type':k,'size':st.st_size,'allocated':st.st_blocks*512,'dev':st.st_dev,'ino':st.st_ino,'mtime_ns':st.st_mtime_ns,'nlink':st.st_nlink,'sha256':digest,'inside_compiler_build_directory':inside}
   rows.append(row)
 (STORE/'hashed-inventory.json').write_text(json.dumps(rows)+'\n')
 print('Hashed',len(rows),'candidate-like files',flush=True)
 image=json.loads((REPO/'docs/test-results/2026-11-02-092049Z-3668193/evidence/integration-static.json').read_text())['image_sha256']
 controls=['.config','built-in.a','vmlinux.o',image];negative='MODELOS_PRUNE_NEGATIVE_3f1b8ad3fe124c269076e0c554413e82.o'
 patterns=sorted({x['basename'] for x in rows}|{x['sha256'] for x in rows}|set(controls)|{negative})
 pat=STORE/'patterns.txt';pat.write_text('\n'.join(patterns)+'\n');hits=set();commands=[]
 refs=[sp.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),sp.check_output(['git','-C','/workspaces/repository','rev-parse','HEAD'],text=True).strip()]
 # One linear extraction query avoids a many-thousand-pattern comparison per line.
 regex=r'([-A-Za-z0-9_.+]*[.](o|a|cmd|d|mod|s|bc|ll|su|gcno|gcda)[-A-Za-z0-9_.+]*|[a-fA-F0-9]{64,}|[.]config|llvmcache-[-A-Za-z0-9_.+]+|[.]tmp_[-A-Za-z0-9_.+]+|[-A-Za-z0-9_.+]*[.](rmeta|rlib|dwo|dwp|nm-sort|symtypes|symversions|S|c|h|rs|lds)[-A-Za-z0-9_.+]*)'
 refs=list(dict.fromkeys(refs+[sp.check_output(['git','-C',str(REPO),'rev-parse','origin/main'],text=True).strip()]))
 for cwd,args in [(REPO,refs), (Path('/workspaces/repository'),[])]:
  cmd=['git','-c','grep.threads=4','-C',str(cwd),'grep','-a','-h','-o','-E',regex,*args,'--'];commands.append(cmd)
  with (STORE/('git-grep-fast-'+str(len(commands))+'.matches')).open('w') as output:rc=sp.run(cmd,stdout=output,env={**os.environ,'LC_ALL':'C'}).returncode
  assert rc in (0,1),rc
  hits.update(x.strip().lower() for x in (STORE/('git-grep-fast-'+str(len(commands))+'.matches')).read_text().splitlines() if x.strip())
 for ref in refs:hits.update(sp.check_output(['git','-C',str(REPO),'ls-tree','-r','--name-only',ref],text=True).lower().splitlines())
 hits.update(sp.check_output(['git','-C','/workspaces/repository','ls-files'],text=True).lower().splitlines())
 names={x['basename'].lower() for x in rows};filetokens=[x for x in hits if '.' in x]
 namehits={n for n in names if any(n in hit for hit in filetokens)}
 hashhits=set()
 for token in hits:
  for z in re.findall('[0-9a-f]{64,}',token):hashhits.update(z[i:i+64] for i in range(len(z)-63))
 hits.update(hashhits)
 assert all(c.lower() in hits or c.lower() in namehits for c in controls),[(c,c.lower() in hits or c.lower() in namehits) for c in controls]
 assert not any(negative.lower() in x for x in hits)
 # Direct literal positive checks independently validate the extraction scan.
 for c in controls:
  rc=sp.run(['git','-c','grep.threads=4','-C',str(REPO),'grep','-a','-i','-q','-F','-e',c,*refs,'--']).returncode
  assert rc==0,('literal positive control failed',c,rc)
 for x in rows:
  reasons=[]
  if not x['inside_compiler_build_directory']:reasons.append('outside_known_build_output_directory')
  if not re.fullmatch('[-A-Za-z0-9_.+]+',x['basename']):reasons.append('basename_outside_extraction_grammar_preserved')
  if x['basename'].lower() in namehits:reasons.append('bare_name_in_tracked_repository')
  if x['sha256'].lower() in hits:reasons.append('sha256_in_tracked_repository')
  # These dynamic consumers are not discoverable by bare-name grep alone.
  if x['type'] in ['objects','archives'] or x['basename'].endswith('.o.cmd'):reasons.append('kernel_inventory_measure_dynamic_reader')
  if x['type']=='assembly' and x['basename'] not in ['bounds.s','asm-offsets.s']:reasons.append('assembly_not_proven_generated')
  with Path(x['path']).open('rb') as f:head=f.read(20)
  if head[:4]==b'\x7fELF':reasons.append('ELF_preserved')
  if x['type'] in ['generated_source_preserved','config_command_preserved']:reasons.append('source_or_config_preserved')
  if x['basename'].endswith(('.symtypes','.symversions')):reasons.append('symbol_hash_metadata_preserved')
  if x['nlink']!=1:reasons.append('multiple_hardlinks_preserved')
  x['keep_reasons']=reasons;x['eligible']=not reasons
 j={'mode':'dry-run','recorded_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'root':str(BASE),'scope':'test tree only; audit and all other owners excluded','refs':refs,'git_grep_commands':commands,'git_grep_flags':'-a all tracked binary/text blobs; -E extracts maximal ASCII tokens containing every candidate suffix or 64+ hex digits; substring closure handles embedded/overlapping bare names; every overlapping 64-digit window handles SHA case-insensitively; direct -F positive controls validate extraction','tracked_tree_sha256':hashlib.sha256(sp.check_output(['git','-C',str(REPO),'ls-tree','-r','HEAD'])).hexdigest(),'positive_controls':controls,'negative_control':negative,'controls_pass':True,'inventory':stats(rows),'eligible':stats([x for x in rows if x['eligible']]),'keep_reason_counts':dict(collections.Counter(r for x in rows for r in x['keep_reasons'])),'reader_evidence':{'files':['kernel/measure.py','kernel/inventory.py','kernel/inventory-groups.py'],'rule':'Preserve archives and objects plus .o.cmd command files: inventory/measurement scripts enumerate archive members and read object sizes and source/compiler commands dynamically','acceptance':'tests/run.py outside creates unique clean detached snapshot and fresh build directories; tests/sandbox.sh private namespace; all/unit/kernel/integration never read an older test run intermediate'},'files':rows}
 (STORE/'dry-run.json').write_text(json.dumps(j,indent=2)+'\n')
 print(json.dumps({k:j[k] for k in ['inventory','eligible','keep_reason_counts','controls_pass']},indent=2),flush=True)
else:raise SystemExit('Only dry-run implemented until evidence review')
