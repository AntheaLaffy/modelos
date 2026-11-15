#!/usr/bin/env python3
"""Build the sole Rust runtime and link it into the canonical boot substrate.

The archive stage is explicit: it never publishes a boot-qualified receipt.
No model tensors, dimensions or Programs are compiled into this runtime.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from tools.paths import paths
from eval.result import source_identity
from eval.build import metadata

ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-unknown-none"
HOST = "x86_64-unknown-linux-gnu"


def commands(build):
    return ["cargo", "build", "--jobs=4", "--release", "--target="+TARGET,
        "-Zbuild-std=core,compiler_builtins", "-Zbuild-std-features=compiler-builtins-mem",
        "--manifest-path", str(ROOT/"kernel/role/Cargo.toml")]


def untracked_diff(root):
    """Retain untracked WIP as evidence, without creating a source copy.

    The caller holds both build leases exclusively. Git supplies the same
    non-ignored file set reported by status; binary patches preserve bytes too.
    This records inputs, and never admits, rejects or classifies source files.
    """
    names=subprocess.check_output(["git","ls-files","--others","--exclude-standard","-z"],cwd=root)
    patches={}
    for raw in names.split(b"\0"):
        if not raw:continue
        name=os.fsdecode(raw)
        result=subprocess.run(["git","diff","--no-ext-diff","--no-index","--binary","--","/dev/null",name],cwd=root,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if result.returncode not in (0,1):
            raise RuntimeError("Cannot retain untracked build input: "+name+": "+os.fsdecode(result.stderr))
        patches[name]=result.stdout.decode("utf-8",errors="surrogateescape")
    return patches


def publish(path, data):
    candidate=path.with_suffix(path.suffix+".next")
    candidate.write_text(json.dumps(data,indent=2)+"\n")
    candidate.replace(path)


def native_images(inputs):
    from serve.image.model_disk import catalog_inputs,tokenizer_input,text_inputs
    rows=catalog_inputs(inputs,default_catalog=inputs.get("catalog"))
    tokenizer=tokenizer_input(rows[0])
    return rows,tokenizer,text_inputs(rows,tokenizer)


def graph_images(inputs,native):
    """Attach existing immutable Image disks; never regenerate a C data table."""
    from serve.image.flash_parts import source_identity,model_identity
    from serve.image.model_disk import device_name
    result=[];sources={};next_device=len(native)
    keys={r.get('manifest',{}).get('catalog',{}).get('key') for r in native}
    names={r.get('manifest',{}).get('catalog',{}).get('name') for r in native}
    for row in inputs.get("graph_models",[]):
        parts=json.loads(Path(row["parts_manifest"]).read_text())
        weight=parts["weights"]
        if source_identity(Path(weight["path"]))!=weight:
            raise ValueError("Selected graph Image weight identity changed")
        path=Path(parts["path"])
        if path.stat().st_size!=parts["bytes"] or path.resolve()==Path(weight["path"]).resolve():
            raise ValueError("Graph cold parts must be their own bounded disk")
        identity=model_identity(parts)
        if identity['key'] in keys or identity['name'] in names:raise ValueError('Model catalogue identities must be unique')
        if row.get('catalog'):
            catalog=tomllib.loads((ROOT/row['catalog']).read_text())
            if any(catalog[k]!=identity[k] for k in ('key','name')):raise ValueError('Graph catalogue differs from selected Image')
            identity['architecture']=catalog['architecture']
        keys.add(identity['key']);names.add(identity['name'])
        source=sources.get(weight['path'])
        if source is None:
            source=dict(path=weight["path"],bytes=weight["bytes"],device=device_name(next_device));next_device+=1
            sources[weight['path']]=source
        elif source['bytes']!=weight['bytes']:raise ValueError('Shared Graph source capacity changed')
        parts=dict(parts,device=device_name(next_device),source=source);next_device+=1
        result.append(dict(source,parts_disk=parts,model=identity))
    # Former offload_* fields describe a producer, not a validated model disk.
    # A model producer publishes its Image first; the build only attaches it.
    if inputs.get("offload_data") and not result:
        raise ValueError("Select the existing graph Image with graph_models/parts_manifest")
    return result


def image(build,inputs,rows,tokenizer,graphs):
    from serve.image.native_boot import prepare_program
    from serve.image.disk import prepare,retire_superseded
    from serve.image.boot_memory import required_memory_mib
    plan,_,boot=prepare_program(inputs["native_boot"],build/"boot")
    base=boot["named_program"]["parameters"]["plan_base"]
    segments=[(1,0x300000000,tokenizer),(4,base,plan)]
    native=[r["disk"] for r in rows]
    segments.extend((6,0,Path(r["path"])) for r in native)
    disks=list(native)
    for graph in graphs:
        parts=graph["parts_disk"]
        for kind in (7,8):segments.append((kind,0,Path(parts["path"])))
        disks.extend([graph,parts])
    arenas=inputs["boot_arenas"]
    occupied=[pa+count for pa,count,_ in arenas]
    occupied.extend(pa+((path.stat().st_size+511)&~511) for _,pa,path in segments if pa)
    high=max(occupied)
    required=required_memory_mib(high,inputs.get("role_memory_mib"))
    disk=prepare(build,paths["images"],segments,arenas,external_natives=native,
        external_graphs=graphs)
    cleanup=retire_superseded(build,output_locked=True)
    return dict(disk=str(disk),model_disks=disks,required_memory_mib=required,
        boot_physical_end=high,image_cleanup=cleanup,bringup_component=boot)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=paths["build"])
    p.add_argument("--inputs",type=Path,default=ROOT/"serve/image/inputs.json")
    p.add_argument("--runtime-only",action="store_true",help="Compile the Rust archive, without a boot receipt")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args();build=a.out.resolve()
    if build!=paths["build"].resolve():
        raise ValueError("This Workspace has one canonical build directory")
    build.mkdir(parents=True,exist_ok=True)
    # The public builder owns both locks. Callers do not hold another EX lease
    # around this process; readers retain both SH leases while using artifacts.
    with ExitStack() as held:
        for path in [build.with_name(build.name+".lock"),build/".build.lock"]:
            f=held.enter_context(path.open("a"));fcntl.flock(f,fcntl.LOCK_SH if a.dry_run else fcntl.LOCK_EX)
        spec=json.loads(a.inputs.read_text())
        rows,tokenizer,text=native_images(spec)
        graphs=graph_images(spec,rows)
        if a.dry_run:
            print(json.dumps(dict(scope="runtime-archive" if a.runtime_only else "system",
                output=str(build),command=commands(build),models=[r["disk"] for r in rows],graphs=graphs),indent=2))
            return
        # The canonical Kbuild is permanent for this source tree. Never put
        # the retired C envelope back after a build or an archive-only check.
        linux=paths["sources"]/"linux"
        makefile=linux/"init/modelos_role/Makefile"
        kbuild=(ROOT/"os/boot/Kbuild").read_bytes()
        if makefile.read_bytes()!=kbuild:
            makefile.write_bytes(kbuild)
        old_receipt=build/"build-done.json"
        if old_receipt.exists():
            prior=json.loads(old_receipt.read_text())
            history=paths["state"]/"evidence/build-receipts"
            history.mkdir(parents=True,exist_ok=True)
            saved=history/(str(prior.get("repo","unknown"))+".json")
            if not saved.exists():saved.write_bytes(old_receipt.read_bytes())
            old_receipt.unlink()
        receipt=build/"runtime-build.json"
        identity=source_identity(ROOT)
        # The kernel's `make LLVM=1` resolves `clang`, `ld.lld` and the
        # `llvm-*` tools by bare name; the toolchain ships them unversioned
        # only under its llvm-19 bin directory, so that directory is on PATH
        # for every step of the build.
        llvm=paths["toolchain"]/"usr/lib/llvm-19/bin"
        # objtool is a host program the kernel builds, and it needs libelf:
        # the headers and the library are in the same toolchain root, so the
        # host compile and link get those two paths and nothing else.
        host=paths["toolchain"]/"usr"
        env=dict(os.environ,CARGO_TARGET_DIR=str(build/"cargo"),RUSTC_BOOTSTRAP="1",
            PATH=":".join([str(llvm),os.environ.get("PATH","")]),
            HOSTCFLAGS="-I"+str(host/"include"),
            HOSTLDFLAGS="-L"+str(host/"lib/x86_64-linux-gnu"),
            RUSTFLAGS="-Crelocation-model=static -Ccode-model=kernel -Cno-redzone=yes -Cforce-unwind-tables=no -Cpanic=abort -Cjump-tables=no")
        record=dict(pass_=False,scope="runtime-archive",source_identity=identity,inputs=str(a.inputs.resolve()),
            source_status=subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True),
            # Both EX leases are held: retain the exact tracked WIP that the
            # compiler consumes, not just a list of dirty filenames.
            # A peer may publish a commit without changing the frozen files.
            # Anchor this patch to the recorded identity, never a later HEAD.
            source_diff_base=identity["commit"],
            source_diff=subprocess.check_output(["git","diff","--no-ext-diff","--binary",identity["commit"],"--"],cwd=ROOT,text=True),
            source_untracked_diff=untracked_diff(ROOT),
            compiler=subprocess.check_output(["rustc","-Vv"],text=True),command=commands(build))
        publish(receipt,record)
        # These are retired Cargo outputs, never jobs, recordings or results.
        shutil.rmtree(build/"role-runtime/target",ignore_errors=True)
        shutil.rmtree(build/"core-target",ignore_errors=True)
        subprocess.run(commands(build),cwd=ROOT,env=env,check=True)
        archive=build/"cargo"/TARGET/"release/libmodelos_role_runtime.a"
        out=build/"init/modelos_role/role-runtime.o";out.parent.mkdir(parents=True,exist_ok=True)
        tc=paths["toolchain"]/"usr"
        linker=tc/"lib/llvm-19/bin/ld.lld"
        # The text component is the one part built over `std`: it carries the
        # tokenizer and the SSE encoders, and the role links it as the same
        # staticlib the host loads over `dlopen`. It is a second cargo build
        # because it is genuinely a different crate with a different profile.
        # Its own flags: the role's `-Ccode-model=kernel -Cpanic=abort` with no
        # unwinder is for a freestanding image, and this crate sets its own
        # `panic = "abort"` profile for the host target. No jump tables, because
        # objtool cannot follow a switch's table into a Rust frame.
        # `-Zbuild-std` because the flag has to reach `core` itself: a
        # precompiled std still carries its own jump tables, which is exactly
        # the switch objtool cannot follow.
        subprocess.run(["cargo","rustc","--locked","--release", "--target="+HOST,
            "-Zbuild-std=std,panic_abort", "--manifest-path",
            str(ROOT/"os/server/text/Cargo.toml"),"--lib","--crate-type","staticlib"],
            cwd=ROOT,env=dict(env,RUSTFLAGS="-Cjump-tables=no"),check=True)
        text_archive=build/"cargo"/HOST/"release"/"libmodelos_production_text.a"
        # One archive: the NIC stack is a module of the core crate, so there is
        # no second object and no second copy of `core` to reconcile. The whole
        # archive is kept because the role's roots are referenced from
        # `head.o`, not from inside it.
        #
        # The text crate is `std`, so it carries its own copy of `core` and of
        # the compiler builtins - 221 symbols the core archive also defines.
        # Both archives merge into the one runtime object the Kbuild names, so
        # the kernel link sees one definition of each and `obj-y` stays one
        # object; the first definition of a builtin wins, which is the same
        # one the role already used.
        # The text archive is pulled, not wholly kept: `mos_text_*` are roots
        # the role references, and keeping the whole archive would drag in
        # compiler-builtin bodies (`fma`) that objtool cannot decode and
        # nothing calls.
        subprocess.run([str(linker),"-r","--whole-archive",str(archive),
            "--no-whole-archive",str(text_archive),"--allow-multiple-definition",
            "-o",str(out)],check=True)
        record.update(pass_=True,archive=metadata(archive),object=metadata(out),
            models=[r["disk"] for r in rows],graphs=graphs,
            boundary="Rust archive only; no linked kernel, boot, device or serving qualification")
        publish(receipt,record)
        if a.runtime_only:
            print(json.dumps(record,indent=2));return
        shutil.copyfile(ROOT/"kernel/modelos.config",build/".config")
        subprocess.run(["make","-C",str(linux),"O="+str(build),"LLVM=1","olddefconfig"],env=env,check=True)
        subprocess.run(["make","-C",str(linux),"O="+str(build),"LLVM=1","-j4","bzImage"],env=env,check=True)
        product=image(build,spec,rows,tokenizer,graphs)
        final=dict(pass_=True,repo=identity["commit"],source_identity=identity,
            kernel=str(build/"arch/x86/boot/bzImage"),runtime=record,native_text_catalog=text,
            image_inputs=str(a.inputs.resolve()),**product)
        publish(build/"build-done.json",final)
        print(json.dumps(final,indent=2))


if __name__=="__main__":main()
