#!/usr/bin/env python3
"""Build the sole Rust runtime and link it into the canonical boot substrate.

The archive stage is explicit: it never publishes a boot-qualified receipt.
No model tensors, dimensions or Programs are compiled into this runtime.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib
from tools.paths import build_locks, paths
from eval.result import source_identity
from eval.build import metadata, reusable, state

ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-unknown-none"
HOST = "x86_64-unknown-linux-gnu"


def commands(build, cargo_features=()):
    return ["cargo", "build", "--jobs="+os.environ.get("CARGO_BUILD_JOBS", "4"), "--release", "--target="+TARGET,
        "-Zbuild-std=core,alloc,compiler_builtins", "-Zbuild-std-features=compiler-builtins-mem",
        "--manifest-path", str(ROOT/"kernel/role/Cargo.toml")] + (
            ["--features", ",".join(cargo_features)] if cargo_features else [])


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


def native_images(inputs, refresh):
    from kernels.capture.image.model_disk import catalog_inputs,tokenizer_input,text_inputs
    if refresh:
        from tools.arch.publish import with_records
        for model in inputs.get("native_models") or [inputs["native_model"]]:
            directory = Path(model["directory"])
            with_records(directory, directory)
    rows=catalog_inputs(inputs,default_catalog=inputs.get("catalog"))
    tokenizer=tokenizer_input(rows[0])
    return rows,tokenizer,text_inputs(rows,tokenizer)


def graph_images(inputs,native,refresh):
    """Attach existing immutable Image disks; never regenerate a C data table."""
    from kernels.capture.image.flash_parts import source_identity,model_identity
    from kernels.capture.image.model_disk import device_name
    result=[];sources={};next_device=len(native)
    keys={r.get('manifest',{}).get('catalog',{}).get('key') for r in native}
    names={r.get('manifest',{}).get('catalog',{}).get('name') for r in native}
    for row in inputs.get("graph_models",[]):
        parts=json.loads(Path(row["parts_manifest"]).read_text())
        parts = dict(parts, path=str(Path(row.get("parts_disk", parts["path"])).resolve()))
        if refresh:
            from tools.arch.flash import refresh as refresh_graphs
            parts = refresh_graphs(parts, row["parts_manifest"])
        # The retained producer manifest is provenance. A permitted move of
        # the SAME pack changes its path/device/inode, not its Image geometry.
        recorded=parts["weights"]
        weight=source_identity(Path(row.get("weights_disk",recorded["path"])))
        if weight["bytes"]!=recorded["bytes"]:
            raise ValueError("Selected graph Image weight extent changed")
        path=Path(row.get("parts_disk",parts["path"])).resolve()
        parts=dict(parts,path=str(path),weights=weight)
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
    from kernels.capture.native import prepare_program
    from kernels.capture.image.disk import prepare,retire_superseded
    from kernels.capture.image.boot_memory import required_memory_mib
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
        external_graphs=graphs,kernel=build/"arch/x86/boot/bzImage")
    cleanup=retire_superseded(build,output_locked=True)
    published=json.loads((build/"image.json").read_text())
    return dict(disk=str(disk),boot_format=published["boot_format"],
        system_payload_offset=published["payload_offset"],
        system_payload_bytes=published["payload_bytes"],
        model_disks=disks,required_memory_mib=required,
        boot_physical_end=high,image_cleanup=cleanup,bringup_component=boot)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=paths["build"])
    p.add_argument("--inputs",type=Path,default=ROOT/"kernels/capture/image/inputs.json")
    p.add_argument("--runtime-only",action="store_true",help="Compile the Rust archive, without a boot receipt")
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--debug-info",action="store_true",help="Keep DWARF in the same canonical runtime/kernel for debugger observations")
    p.add_argument("--disable-demand-paging",action="store_true",help="Use eager KV backing and owner growth instead of first-touch tail placement")
    p.add_argument("--disable-counter-placement",action="store_true",help="Keep demand KV blocks in their initial tiers; retain counter collection and instance pressure policy")
    p.add_argument("--disable-large-pages",action="store_true",help="Use 4 KiB leaves for managed model mappings")
    p.add_argument("--disable-copy-engines",action="store_true",help="Use compute contexts for data copies; retain control-copy ownership")
    p.add_argument("--disable-runlist-priority",action="store_true",help="Assign new latency and batch Instances to the original Low compute context")
    p.add_argument("--disable-compute-preemption",action="store_true",help="Request WFI instead of CTA in the initial live GSP schedule")
    p.add_argument("--trace",action="store_true",help="Diagnostic trace: round timings, native window/Commit/Version positions and each Step Object's owner, tier and physical range (os/log/trace.rs)")
    a=p.parse_args();build=a.out.resolve()
    cargo_features=[name for name,chosen in [
        ("no-large-pages",a.disable_large_pages),
        ("no-demand-paging",a.disable_demand_paging),
        ("no-counter-placement",a.disable_counter_placement),
        ("no-copy-engines",a.disable_copy_engines),
        ("no-runlist-priority",a.disable_runlist_priority),
        ("no-compute-preemption",a.disable_compute_preemption),
        ("trace",a.trace)] if chosen]
    if build!=paths["build"].resolve():
        raise ValueError("This Workspace has one canonical build directory")
    # A hit is the whole answer: the receipt stands, the outputs stand, and
    # nothing below runs - no lease an EX holder would wait on, no compile, no
    # link. `--dry-run` still prints the command, because it asks what would
    # run rather than whether it would.
    if not a.dry_run:
        receipt=build/"build-done.json"
        if receipt.exists():
            current=state(ROOT,a.inputs,linux_source=paths["sources"]/"linux")
            prior=json.loads(receipt.read_text())
            if reusable(prior,current) and prior.get('runtime',{}).get('debug_info',False)==a.debug_info and prior.get('runtime',{}).get('cargo_features',[])==cargo_features:
                print(json.dumps(dict(build_reused=True,output=str(build),
                    receipt=str(receipt),scope="system"),indent=2))
                raise SystemExit(0)
    build.mkdir(parents=True,exist_ok=True)
    # The public builder owns both locks. Callers do not hold another EX lease
    # around this process; readers retain both SH leases while using artifacts.
    with build_locks(build, exclusive=not a.dry_run) as held:
        spec=json.loads(a.inputs.read_text())
        rows,tokenizer,text=native_images(spec, refresh=not a.dry_run)
        graphs=graph_images(spec,rows,refresh=not a.dry_run)
        if a.dry_run:
            print(json.dumps(dict(scope="runtime-archive" if a.runtime_only else "system",
                output=str(build),command=commands(build,cargo_features),cargo_features=cargo_features,debug_info=a.debug_info,
                production_math_command=[sys.executable,str(ROOT/"kernels/capture/cpu.py")],
                production_math_output=str(build/"offload/cpu-production/production.o"),
                models=[r["disk"] for r in rows],graphs=graphs),indent=2))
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
        # What reuse is decided on: the source and input state as it stood
        # before this build touched anything. A build that changes its own
        # inputs (a generated file it then tracks) is not reusable, so the
        # state is compared again after the image is written.
        initial=state(ROOT,a.inputs,linux_source=paths["sources"]/"linux")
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
        if a.debug_info:
            env['RUSTFLAGS'] += ' -Cdebuginfo=2'
        record=dict(pass_=False,scope="runtime-archive",source_identity=identity,inputs=str(a.inputs.resolve()),
            debug_info=a.debug_info,cargo_features=cargo_features,rustflags=env['RUSTFLAGS'],
            source_status=subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True),
            # Both EX leases are held: retain the exact tracked WIP that the
            # compiler consumes, not just a list of dirty filenames.
            # A peer may publish a commit without changing the frozen files.
            # Anchor this patch to the recorded identity, never a later HEAD.
            source_diff_base=identity["commit"],
            source_diff=subprocess.check_output(["git","diff","--no-ext-diff","--binary",identity["commit"],"--"],cwd=ROOT,text=True),
            source_untracked_diff=untracked_diff(ROOT),
            compiler=subprocess.check_output(["rustc","-Vv"],text=True),command=commands(build,cargo_features))
        publish(receipt,record)
        # These are retired Cargo outputs, never jobs, recordings or results.
        shutil.rmtree(build/"role-runtime/target",ignore_errors=True)
        shutil.rmtree(build/"core-target",ignore_errors=True)
        subprocess.run(commands(build,cargo_features),cwd=ROOT,env=env,check=True)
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
        # This guest supplies no Linux getrandom syscall. Use upstream's
        # CPUID-checked RDRAND backend, also shared by std's libc entropy call.
        text_flags='-Cjump-tables=no --cfg getrandom_backend="rdrand"'
        text_command=["cargo","rustc","--locked","--release", "--target="+HOST,
            "-Zbuild-std=std,panic_abort", "--manifest-path",
            str(ROOT/"os/server/text/Cargo.toml"),"--features","freestanding",
            "--lib","--crate-type","staticlib"]
        record['text']=dict(command=text_command,rustflags=text_flags,
            entropy_backend="upstream getrandom0.3.4 RDRAND; no Linux syscall")
        subprocess.run(text_command,cwd=ROOT,env=dict(env,RUSTFLAGS=text_flags),check=True)
        text_archive=build/"cargo"/HOST/"release"/"libmodelos_production_text.a"
        # The CPU lane's Rust adapter calls the unchanged vendor kernels.
        # This is their sole producer/output; it runs under these same two EX
        # leases and the producer's own CPU-object lease, never in a cache.
        math_command=[sys.executable,str(ROOT/"kernels/capture/cpu.py")]
        subprocess.run(math_command,cwd=ROOT,env=env,check=True)
        math_object=build/"offload/cpu-production/production.o"
        record["production_math"]=dict(command=math_command,object=metadata(math_object),
            undefined=subprocess.check_output(["nm","-u",str(math_object)],text=True).splitlines(),
            sources=[metadata(p)for p in [
                paths["offload_source"]/"src/kernels/cpu/nvfp4_avx2.cpp",
                paths["offload_source"]/"src/kernels/cpu/iq_avx2.cpp",
                paths["offload_source"]/"src/kernels/cpu/q2_avx2.cpp",
                paths["llama_source"]/"ggml/src/ggml-cpu/arch/x86/quants.c"]])
        # One archive: the NIC stack is a module of the core crate, so there is
        # no second object and no second copy of `core` to reconcile. The whole
        # archive is kept because the role's roots are referenced from
        # `head.o`, not from inside it.
        #
        # The text crate is `std`, so it carries its own copy of `core` and of
        # the compiler builtins - 221 symbols the core archive also defines.
        # One object holds both archives, which is what keeps `obj-y` at one
        # object and lets the first definition of a builtin win, the same one
        # the role already used. The merge is also required: separate objects
        # are refused by the `vmlinux.o` stage over the second copy of
        # `__rust_probestack`, before the final link that would allow it.
        #
        # A script, because `ld.lld -r` without one drops `SHF_TLS` from the
        # sections it merges while keeping the `STT_TLS` symbols, and the
        # final link then refuses the object.
        script = build/"init/modelos_role/tls.lds"
        script.write_text(
            "SECTIONS {\n"
            " .tdata : { *(.tdata .tdata.*) }\n"
            " .tbss : { *(.tbss .tbss.*) *(.tls_common) }\n"
            "}\n")
        # The text archive is pulled, not kept whole: its `mos_text_*` are the
        # only members the runtime references, and keeping all of it drags in
        # compiler-builtin bodies (`fma`) that objtool cannot decode and
        # nothing calls. `-u` names the roots, because the reference from the
        # runtime object is resolved in this same merge.
        subprocess.run([str(linker),"-r","--script",str(script),
            "--whole-archive",str(archive),"--no-whole-archive",
            "-u","mos_text_init","-u","mos_text_http_event","-u","mos_text_http_prepare",
            "-u","mos_text_http_adopt","-u","mos_text_http_reserve","-u","mos_text_http_available","-u","mos_text_http_drop",
            str(text_archive),str(math_object),"--allow-multiple-definition","-o",str(out)],check=True)
        # The text crate keeps its own copy of `core` and of the compiler
        # builtins, so its object and the runtime's define the same symbols;
        # they meet in the kernel link, which is told to keep the first.
        # TLS needs a script here: `ld.lld -r` without one drops `SHF_TLS`
        # from what it merges while keeping the `STT_TLS` symbols, and the
        # final link then refuses the object.
        script = build/"init/modelos_role/tls.lds"
        script.write_text(
            "SECTIONS {\n"
            " .tdata : { *(.tdata .tdata.*) }\n"
            " .tbss : { *(.tbss .tbss.*) *(.tls_common) }\n"
            "}\n")

        record.update(pass_=True,archive=metadata(archive),object=metadata(out),
            models=[r["disk"] for r in rows],graphs=graphs,
            boundary="Rust archive only; no linked kernel, boot, device or serving qualification")
        publish(receipt,record)
        if a.runtime_only:
            print(json.dumps(record,indent=2));return

        # The client every job runs, installed from the tree rather than
        # compiled beside the kernel: `eval/loadgen/client.py` is the only
        # implementation (9711ddba), and a job names `<job>/loadgen CONFIG`
        # for ModelOS and for every baseline alike. Nothing used to write this
        # path, so `eval/job.py` fell back to the ELF files a job had cached
        # from 2026-11-14, whose C source was already deleted.
        client=build/"client"
        client.mkdir(parents=True,exist_ok=True)
        loadgen=client/"loadgen"
        shutil.copyfile(ROOT/"eval/loadgen/client.py",loadgen)
        loadgen.chmod(0o755)
        # A path, not a nested record: `eval/job.py:1139` copies whatever
        # this names, and it falls back to the same path when absent.
        record["loadgen"]=str(loadgen)
        publish(receipt,record)
        shutil.copyfile(ROOT/"kernel/modelos.config",build/".config")
        subprocess.run(["make","-C",str(linux),"O="+str(build),"LLVM=1","olddefconfig"],env=env,check=True)
        subprocess.run(["make","-C",str(linux),"O="+str(build),"LLVM=1","-j4","bzImage"],env=env,check=True)
        product=image(build,spec,rows,tokenizer,graphs)
        after=state(ROOT,a.inputs,linux_source=paths["sources"]/"linux")
        final=dict(pass_=True,repo=identity["commit"],source_identity=identity,
            kernel=str(build/"arch/x86/boot/bzImage"),runtime=record,
            loadgen=record["loadgen"],native_text_catalog=text,
            image_inputs=str(a.inputs.resolve()),
            reuse_state=initial if after==initial else None,
            reuse_outputs=[metadata(build/"arch/x86/boot/bzImage"),
                metadata(product["disk"])],
            **product)
        publish(build/"build-done.json",final)
        print(json.dumps(final,indent=2))


if __name__=="__main__":main()
