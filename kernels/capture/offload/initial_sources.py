#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original initialization from one capture, with exact source-file provenance."""
import argparse
import bisect
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from kernels.capture.image.metadata import producer_commit,read_json,source_arguments
from kernels.capture.image.catalog import HEADER,EXTENT

PAGE=4096
MISSING=(1<<64)-1
FILE=1<<63
EVENT=struct.Struct("<IIQQQQqII")

def union(rows):
    out=[]
    for a,b in sorted(rows):
        if a<0 or b<=a:raise ValueError("Invalid owned source interval")
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out

class Catalog:
    def __init__(self,path,pack,files):
        path,pack=Path(path),Path(pack)
        meta=read_json(path.with_suffix(".json").read_text());raw=path.read_bytes()
        if len(raw)<HEADER.size:raise ValueError("Truncated source catalog")
        h=HEADER.unpack_from(raw)
        magic,version,header,bytes_,capacity,logical,count,objects,at,object_at=h[:10]
        if (magic!=b"MOSCAT02" or version!=2 or header!=HEADER.size or bytes_!=len(raw)
            or capacity!=pack.stat().st_size or logical!=meta["logical_bytes"]
            or at!=HEADER.size or object_at!=at+count*EXTENT.size
            or object_at>len(raw) or objects*80!=len(raw)-object_at):
            raise ValueError("Changed admitted source catalog")
        self.extents=[];end=0
        for i in range(count):
            start,physical,size=EXTENT.unpack_from(raw,at+i*EXTENT.size)
            if start!=end or size<=0 or size>logical-end or physical>capacity or size>capacity-physical:
                raise ValueError("Invalid source catalog extent")
            self.extents.append((start,physical,size));end+=size
        if end!=logical:raise ValueError("Incomplete source catalog")
        self.starts=[e[0] for e in self.extents];self.logical=logical
        self.files={};roots=set()
        for key,f in files.items():
            matches=[(name,row) for name,row in meta["sources"].items()
                     if f["path"].endswith(name) and f["bytes"]==row["bytes"]]
            if len(matches)!=1:raise ValueError("Source file lacks a unique admitted catalog extent")
            name,row=matches[0];roots.add(f["path"][:-len(name)])
            if row["logical"]<0 or row["bytes"]>logical-row["logical"]:
                raise ValueError("Source file exceeds catalog")
            self.files[int(key)]=dict(f,logical=row["logical"],catalog_path=name)
        if len(roots)!=1:raise ValueError("Recorded source files do not share one model root")

    def parts(self,logical,size):
        at=bisect.bisect_right(self.starts,logical)-1
        while size:
            if at<0 or at>=len(self.extents):raise ValueError("File page exceeds source catalog")
            start,physical,n=self.extents[at];within=logical-start
            if within<0 or within>=n:raise ValueError("File page falls in a catalog hole")
            count=min(size,n-within)
            yield logical,physical+within,count
            size-=count;logical+=count;at+=1

class Initial:
    def __init__(self,state):
        self.image=state
        if state.get("format")!="modelos-strata-state-v1":raise ValueError("Unsupported source checkpoint format")
        if state.get("gaps"):raise ValueError("Source checkpoint has observation gaps")
        # `strata-model-initial` is written by the first one-token Verify::run at position 0. A capture whose
        # prompt goes entirely through the batched Prefill (--short-read 0) has no such call, so it falls back
        # to the load-complete `strata-ready` checkpoint: in the retained capture that has both, the two
        # carry identical model_memory rows (672 each, equal as sets), so the owned bytes are the same.
        rows=[c for c in state["checkpoints"] if c["label"].startswith("strata-model-initial")]
        if not rows:
            rows=[c for c in state["checkpoints"] if c["label"].startswith("strata-ready")]
        if len(rows)!=1:raise ValueError("One exact initialization checkpoint is required")
        self.cp=rows[0];self.cover={c["mapping"]:c for c in self.cp["coverage"]}
        self.views={int(k):v for k,v in state["cpu_mappings"].items() if int(k) in self.cover}
        self.allocations={a["memory"]:a for a in self.cp["allocations"]}
        self.aliases={}
        for m in self.cp["gpu_mappings"]:self.aliases.setdefault(m["memory"],[]).append(m)
        self.owned={}
        for row in state["model_memory"][self.cp["label"]]:
            found=self.binding(row["address"],row["bytes"],row["host"])
            if found is None:raise ValueError("Owned initialization interval is not mapped: "+str(row))
            memory,offset=found
            self.owned.setdefault(memory,[]).append((offset,offset+row["bytes"]))
        self.owned={m:union(rs) for m,rs in self.owned.items()}
        # A layer's placement is its last observation at or before this checkpoint. Residency is published
        # by the first Expert dispatch, so a load-complete checkpoint -- one a batched prompt leaves with no
        # one-token Verify::run at position 0, hence no `strata-model-initial` -- precedes every map; that
        # layer keeps its earliest observation, which is the placement the load produced.
        if not state["tier_maps"]:raise ValueError("Source initialization lacks Expert residency observations")
        first,latest={},{}
        for t in state["tier_maps"]:
            first.setdefault(t["layer"],t)
            if t["seq"]<=self.cp["seq"]:latest[t["layer"]]=t
        self.experts=set()
        for layer,t in {**first,**latest}.items():
            for row in t["experts"]:
                for name in ("ram","gpu"):
                    if row[name]:
                        found=self.binding(row[name],1,name=="ram")
                        if found:self.experts.add(found[0])

    def binding(self,address,size,host):
        if address<=0 or size<=0:raise ValueError("Invalid source ownership extent")
        if host:
            rows={(v["memory"],address-v["cpu"]) for v in self.views.values()
                  if v.get("memory") and v["cpu"]<=address and address+size<=v["cpu"]+v["bytes"]}
        else:
            rows={(v["memory"],v["offset"]+address-v["va"]) for v in self.cp["gpu_mappings"]
                  if v["va"]<=address and address+size<=v["va"]+v["bytes"]}
        if len(rows)>1:raise ValueError("Ambiguous source ownership alias")
        return next(iter(rows)) if rows else None

    def bank(self,memory):
        end=max(b for a,b in self.owned[memory])
        candidates=[(k,v) for k,v in self.views.items() if v.get("memory")==memory and end<=v["bytes"]]
        if not candidates:raise ValueError("Owned source backing lacks indexed CPU view")
        identity,view=candidates[-1]
        a=self.allocations.get(memory);params=bytes.fromhex(a["params"]) if a else b""
        size=struct.unpack_from("<Q",params,64)[0] if len(params)>=72 else view["bytes"]
        video=bool(params and len(params)>=28 and not ((struct.unpack_from("<I",params,24)[0]>>25)&3))
        maps=self.aliases.get(memory,[])
        if size<=0 or size%PAGE or end>size or size>view["bytes"] or not maps:
            raise ValueError(f"Invalid source backing extent memory={memory} size={size} index={view['bytes']} owned_end={end} aliases={len(maps)}")
        aliases=[dict(va=m["va"],bytes=m["bytes"],offset=m["offset"]) for m in maps]
        if any(m["offset"] or m["bytes"]!=size or not m["va"] or m["va"]%PAGE for m in aliases):
            raise ValueError(f"Partial source GPU alias memory={memory} size={size}; needs an explicit view contract")
        return dict(allocation=memory,backing_bytes=size,host_bank=None if video else identity,
                    bank_offset=0,initial_spans=self.owned[memory],aliases=aliases),identity

def prepare(state_path,catalog_path,pack,run,model,output):
    state_path,output=Path(state_path),Path(output)
    state=read_json(state_path.read_text());initial=Initial(state)
    catalog=Catalog(catalog_path,pack,state["files"])
    if not model or not Path(run).is_dir():raise ValueError("Missing source model/run identity")
    arguments=source_arguments(run)
    banks=[];readers={}
    for memory in sorted(initial.owned):
        if memory not in initial.experts:
            bank,identity=initial.bank(memory);banks.append(bank);readers[memory]=identity
    if not banks:raise ValueError("No initialized non-Expert model objects")
    output.mkdir(parents=True,exist_ok=False)
    spans=[];source_bytes=0
    def append(memory,offset,count,kind,source=0,logical=None,file=None):
        row=dict(allocation=memory,offset=offset,bytes=count,kind=kind,source=source)
        if logical is not None:row["logical"]=logical
        if file is not None:row["file"]=file
        if spans:
            p=spans[-1]
            if (p["allocation"]==memory and p["offset"]+p["bytes"]==offset and p["kind"]==kind
                and (kind=="zero" or p["source"]+p["bytes"]==source)
                and (kind!="pack" or (p["logical"]+p["bytes"]==logical and p["file"]==file))):
                p["bytes"]+=count;return
        spans.append(row)
    with ExitStack() as stack:
        raw=stack.enter_context(Path(state["raw"]).open("rb",buffering=0))
        out=stack.enter_context((output/"raw.bin").open("xb"))
        for bank in banks:
            memory=bank["allocation"];identity=readers[memory];view=initial.views[identity]
            index=Path(initial.cover[identity]["index"]).read_bytes()
            if len(index)!=(view["bytes"]+PAGE-1)//PAGE*8:raise ValueError("Changed source page index")
            for begin,end in bank["initial_spans"]:
                at=begin
                while at<end:
                    page,within=divmod(at,PAGE);count=min(end-at,PAGE-within)
                    reference=struct.unpack_from("<Q",index,page*8)[0]
                    if reference==MISSING:raise ValueError("Owned initialization page was not captured")
                    if not reference:append(memory,at,count,"zero")
                    elif reference&FILE:
                        event_at=reference^FILE
                        header=os.pread(raw.fileno(),EVENT.size,event_at-EVENT.size)
                        if len(header)!=EVENT.size:raise ValueError("Truncated source file annotation")
                        magic,kind,seq,a,b,c,file_id,error,n=EVENT.unpack(header)
                        if (magic!=0x31544c4d or kind not in (47,48) or seq>initial.cp["seq"]
                            or b!=identity or c!=page*PAGE or n!=16 or file_id not in catalog.files):
                            raise ValueError("Foreign source file page")
                        data=os.pread(raw.fileno(),8,event_at)
                        if len(data)!=8:raise ValueError("Truncated source file offset")
                        offset=struct.unpack("<Q",data)[0]+within;f=catalog.files[file_id]
                        if offset>f["bytes"] or count>f["bytes"]-offset:raise ValueError("Source file page exceeds its file")
                        target=at
                        for logical,physical,n in catalog.parts(f["logical"]+offset,count):
                            append(memory,target,n,"pack",physical,logical,file_id);target+=n
                        source_bytes+=count
                    else:
                        data=os.pread(raw.fileno(),count,reference+within)
                        if len(data)!=count:raise ValueError("Truncated initialized source bytes")
                        append(memory,at,count,"raw",out.tell());out.write(data)
                    at+=count
        raw_bytes=out.tell()
    result=dict(format="modelos-strata-initial-sources-v1",model=model,producer_commit=producer_commit(),
        initial=initial.cp["label"],initial_seq=initial.cp["seq"],source_run=str(Path(run).resolve()),source_args=arguments,
        source_state=str(state_path.resolve()),source_pack=str(Path(pack).resolve()),
        source_catalog=str(Path(catalog_path).resolve()),source_logical_bytes=catalog.logical,
        raw=str((output/"raw.bin").resolve()),raw_bytes=raw_bytes,
        bytes=sum(s["bytes"] for s in spans),source_bytes=source_bytes,
        excluded_expert_allocations=sorted(initial.experts),
        banks=banks,spans=spans,source_files=catalog.files,
        boundary="Exact initialized owned intervals from this source checkpoint; original file pages use admitted "
                 "catalog logical extents, raw/zero remain explicit; no sibling placement, live activation, output or prefix receipt")
    (output/"image.json").write_text(json.dumps(result,indent=2)+"\n")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("state","catalog","pack","run","model","output"):p.add_argument("--"+name,required=True)
    a=p.parse_args();r=prepare(a.state,a.catalog,a.pack,a.run,a.model,a.output)
    print(json.dumps(dict(banks=len(r["banks"]),spans=len(r["spans"]),raw_bytes=r["raw_bytes"],
                          initialized_bytes=r["bytes"],source_bytes=r["source_bytes"],boundary=r["boundary"])))
if __name__=="__main__":main()
