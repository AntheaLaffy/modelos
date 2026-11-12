"""Admit observed vLLM entries as immutable, unchanged native ELF inputs.

This is a partial kernel library, not a ModelImage or an executable schedule.
Captured arguments are checked against the original ELF and then discarded.
"""
import hashlib
import json
from pathlib import Path

from serve.image.native_programs import pack
from serve.kernels import inventory


def collect(capture, report):
    capture, report = Path(capture).resolve(), Path(report)
    raw = report.read_bytes()
    evidence = json.loads(raw)
    if evidence.get("mutations") != 0 or evidence.get("gaps") != 0:
        raise ValueError("Unqualified graph mutations or capture gaps")
    report_sha = hashlib.sha256(raw).hexdigest()
    decoded = {}
    entries = {}
    accepted = excluded = 0
    for execution in evidence["executions"]:
        for kernel in execution["kernels"]:
            if kernel.get("arguments_match_observed_entry") is not True:
                excluded += 1
                continue
            provenance = kernel["provenance"]
            candidates = kernel["loaded_module_candidates"]
            if provenance.get("status") != "launch_observed" or len(candidates) != 1:
                raise ValueError("Missing unique observed entry")
            candidate = candidates[0]
            pid, module_id = kernel["pid"], candidate["module_id"]
            if (type(pid) is not int or type(module_id) is not int or pid <= 0 or module_id < 0
                    or provenance.get("observed_module_ids") != [module_id]):
                raise ValueError("Module binding disagrees with selected entry")
            path = capture / f"module-{pid}-{module_id}.cubin"
            if path.is_symlink() or not path.is_file() or Path(candidate["file"]).resolve() != path:
                raise ValueError("Original cubin is outside this capture")
            if path not in decoded:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                sections, _ = inventory.elf_sections(path)
                decoded[path] = digest, sections
            digest, sections = decoded[path]
            name = kernel["name"]
            if digest != candidate["sha256"] or ".text." + name not in sections:
                raise ValueError("Original cubin hash or entry changed")
            layout = [list(p) for p in inventory.parameter_layout(sections, name)]
            launch = provenance["launch"]
            if pid != execution["pid"] or launch.get("pid") != pid:
                raise ValueError("Launch and execution process identities disagree")
            if not all(launch.get(k) == kernel[k] for k in ("name", "grid", "block", "dynamic_shared")):
                raise ValueError("Executed launch geometry disagrees with origin")
            parameters = launch.get("parameters", [])
            if (not parameters or layout != candidate["parameter_layout"]
                    or layout != [[p["index"], p["offset"], p["size"]] for p in parameters]):
                raise ValueError("Original argument ABI disagrees with launch")
            for p in parameters:
                if p["size"] <= 0 or len(p["hex"]) != 2 * p["size"]:
                    raise ValueError("Missing original argument bytes")
                if len(bytes.fromhex(p["hex"])) != p["size"]:
                    raise ValueError("Malformed original argument bytes")
            identity = digest, name
            if identity not in entries:
                role = "vllm_" + hashlib.sha256((digest + "\0" + name).encode()).hexdigest()[:16]
                entries[identity] = dict(role=role, entry=name, path=str(path),
                    provenance=dict(source=str(path), sha256=digest,
                                    report=str(report.resolve()), report_sha256=report_sha,
                                    parameter_layout=layout,
                                    boundary="observed original entry/ABI only; no numeric or model qualification"))
            accepted += 1
    if not entries:
        raise ValueError("No verified production entry to admit")
    return sorted(entries.values(), key=lambda e: e["role"]), dict(
        accepted_launches=accepted, excluded_launches=excluded, entries=len(entries),
        complete_schedule=False, external_imports_qualified=False,
        report=str(report.resolve()), report_sha256=report_sha,
        boundary="Partial observed-entry library; unresolved launches are excluded. "
                 "Captured argument values are verification evidence only and are not packed. "
                 "Owner-provided original device imports remain required. "
                 "No complete schedule, numeric, native execution or performance qualification.")


def prepare(capture, report, output):
    entries, evidence = collect(capture, report)
    manifest = pack(entries, output)
    with (Path(output) / manifest["payload"]["file"]).open("rb") as stream:
        for program in manifest["programs"]:
            stream.seek(program["offset"])
            if hashlib.sha256(stream.read(program["bytes"])).hexdigest() != program["provenance"]["sha256"]:
                raise ValueError("Packed ELF bytes changed after admission")
    evidence.update(format="modelos-vllm-entry-library-v1", programs="programs.json")
    (Path(output) / "vllm-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return manifest, evidence
