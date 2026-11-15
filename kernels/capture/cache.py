"""Preserve original compiler-cache artifacts as raw, versioned evidence.

This observer never imports, executes, builds or edits a compiler artifact.
Objects are opaque blobs, not a source checkout or another model/kernel build.
"""
import collections
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile
import time

COMPILER_CACHE_NAMES=('vllm','triton','inductor')

def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except (OSError,IndexError):
        return None


class Collector:
    def __init__(self, sources, output, *, budget=512<<20, max_file=64<<20):
        self.sources=[Path(p).resolve() for p in sources]
        self.output=Path(output).resolve()
        if any(p==self.output or p in self.output.parents or self.output in p.parents for p in self.sources):
            raise ValueError('Capture output must be separate from compiler-cache inputs')
        self.objects=self.output/'objects'
        self.objects.mkdir(parents=True,exist_ok=True)
        self.used=sum(p.stat().st_size for p in self.objects.glob('*.blob'))
        self.budget,self.max_file=budget,max_file
        self.seen={}
        self.counts=collections.Counter()
        self.roots_seen=set()

    def record(self, event, **data):
        self.counts[event]+=1
        with (self.output/'manifest.jsonl').open('a') as out:
            out.write(json.dumps(dict(event=event,observed_ns=time.time_ns(),**data),sort_keys=True)+'\n')

    @staticmethod
    def version(s):
        return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    def capture(self, path):
        try:
            before=path.lstat()
            key=self.version(before)
            if self.seen.get(path)==key:return
            if not stat.S_ISREG(before.st_mode):
                self.seen[path]=key
                self.record('skipped_nonregular',source=str(path));return
            if path.name.endswith(('.lock','.tmp')):
                self.seen[path]=key
                self.record('skipped_transient',source=str(path));return
            if before.st_size>self.max_file:
                self.seen[path]=key
                self.record('skipped_size',source=str(path),bytes=before.st_size);return
            # O_NOFOLLOW plus fd identity prevents a renamed symlink from
            # reading outside the cache. Never dereference a tensor payload.
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
            with os.fdopen(fd,'rb') as source:
                opened=source.fileno()
                if self.version(os.fstat(opened))!=key:
                    self.record('unstable',source=str(path));return
                data=source.read(self.max_file+1)
                if len(data)!=before.st_size or self.version(os.fstat(opened))!=key:
                    self.record('unstable',source=str(path));return
            target=next((p for p in self.objects.glob('*.blob')
                         if p.stat().st_size==len(data) and p.read_bytes()==data),None)
            if target is None:
                target=self.objects/('-'.join(map(str,key))+'.blob')
                if target.exists():raise ValueError('Existing raw observation changed: '+str(target))
                if self.used+len(data)>self.budget:
                    self.seen[path]=key
                    self.record('skipped_budget',source=str(path),bytes=len(data));return
                # Publish with no replacement; another observation must never
                # overwrite an older raw artifact, including after restart.
                fd,tmp=tempfile.mkstemp(prefix='.capturing-',dir=self.objects)
                try:
                    with os.fdopen(fd,'wb') as out:out.write(data)
                    os.link(tmp,target)
                finally:Path(tmp).unlink(missing_ok=True)
                self.used+=len(data)
            self.seen[path]=key
            self.record('artifact',source=str(path),bytes=len(data),
                        object=str(target.relative_to(self.output)),version=list(key))
        except OSError as exc:
            self.record('error',source=str(path),errno=exc.errno,error=str(exc))

    def snapshot(self):
        for root in self.sources:
            if not root.is_dir():continue
            self.roots_seen.add(str(root))
            for directory,dirs,files in os.walk(root,followlinks=False):
                for name in dirs[:]:
                    path=Path(directory)/name
                    if path.is_symlink():
                        self.capture(path);dirs.remove(name)
                for name in files:self.capture(Path(directory)/name)

    def summary(self, reason):
        return dict(reason=reason,counts=dict(self.counts),unique_object_bytes=self.used,
                    budget_bytes=self.budget,max_file_bytes=self.max_file,
                    roots_seen=sorted(self.roots_seen),complete_inventory=False,
                    boundary='Raw original compiler-cache observations only. Stable sampled files; skips/errors retained. Not a complete inventory or executed-module/source identity, GPU execution, numerical or performance qualification.')


def main():
    output,pid=sys.argv[1:]
    pid=int(pid)
    if pid<=1:raise ValueError('An explicit live baseline PID is required')
    collector=Collector([Path('/tmp/baseline-home/.cache')/name for name in COMPILER_CACHE_NAMES],output)
    token=identity(pid)
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    while not stopped and token is not None and identity(pid)==token:
        collector.snapshot()
        time.sleep(1)
    collector.snapshot()
    reason='signal' if stopped else 'baseline_exited_or_pid_changed'
    with (collector.output/f'summary-{os.getpid()}-{time.time_ns()}.json').open('x') as out:
        json.dump(collector.summary(reason),out,indent=2);out.write('\n')


if __name__=='__main__':main()
