"""Admit observed vLLM entries as immutable, unchanged native ELF inputs.

This is a partial kernel library, not a ModelImage or an executable schedule.
Captured arguments are checked against the original ELF and then discarded.
"""
import hashlib
import json
from pathlib import Path

from kernels.capture.image.native_programs import pack
from kernels.capture.recording import inventory
from kernels.capture.recording.entry_identity import fingerprint


def collect(capture, report, *, infer_entries=False):
    if type(infer_entries) is not bool:
        raise ValueError("Entry inference must be an explicit boolean")
    capture, report = Path(capture).resolve(), Path(report)
    raw = report.read_bytes()
    evidence = json.loads(raw)
    if evidence.get("mutations") != 0 or evidence.get("gaps") != 0:
        raise ValueError("Unqualified graph mutations or capture gaps")
    report_sha = hashlib.sha256(raw).hexdigest()
    decoded = {}
    definitions = {}
    identities = {}
    entries = {}
    accepted = excluded = 0
    proofs = {}
    inventory_summary = None

    def check_inventory():
        nonlocal inventory_summary
        if inventory_summary is None:
            raw_summary = (capture.parent / "capture-summary.json").read_bytes()
            summary = json.loads(raw_summary)
            modules = list(capture.glob("module-*-*.cubin"))
            count = summary.get("events", {}).get("module")
            if (summary.get("job_pass") is not True or type(count) is not int or count <= 0
                    or count != len(modules) or any(p.is_symlink() or not p.is_file() for p in modules)
                    or any(summary.get(k) != 0 for k in ("modules_unsaved", "parse_errors", "activity_records_dropped"))
                    or summary.get("observer_issue_examples") != []):
                raise ValueError("Saved capture module inventory changed or incomplete")
            inventory_summary = hashlib.sha256(raw_summary).hexdigest()

    def decode(path):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing original regular cubin")
        if path not in decoded:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            sections, _ = inventory.elf_sections(path)
            decoded[path] = digest, sections
        return decoded[path]

    def defining_files(pid, name):
        key = pid, name
        if key not in definitions:
            found = set()
            for path in capture.glob(f"module-{pid}-*.cubin"):
                if ".text." + name in decode(path)[1]:
                    found.add(path)
            definitions[key] = found
        return definitions[key]

    for execution in evidence["executions"]:
        for kernel in execution["kernels"]:
            bound = kernel.get("arguments_match_observed_entry") is True
            provenance = kernel["provenance"]
            observed = provenance.get("observed_module_ids", [])
            if not bound and (not infer_entries or observed):
                excluded += 1
                continue
            candidates = kernel["loaded_module_candidates"]
            if provenance.get("status") != "launch_observed" or not candidates:
                if bound:
                    raise ValueError("Missing observed entry")
                excluded += 1; continue
            if bound and (len(candidates) != 1 or observed != [candidates[0]["module_id"]]):
                raise ValueError("Missing unique observed entry")
            pid = kernel["pid"]
            name = kernel["name"]
            launch = provenance["launch"]
            if type(pid) is not int or pid <= 0 or pid != execution["pid"] or launch.get("pid") != pid:
                raise ValueError("Launch and execution process identities disagree")
            parameters = launch.get("parameters", [])
            geometry = all(launch.get(k) == kernel[k] for k in ("name", "grid", "block", "dynamic_shared"))
            if not geometry or not parameters:
                if bound:
                    raise ValueError("Executed launch geometry or arguments missing")
                excluded += 1; continue
            for p in parameters:
                if p["size"] <= 0 or len(p["hex"]) != 2 * p["size"]:
                    raise ValueError("Missing original argument bytes")
                if len(bytes.fromhex(p["hex"])) != p["size"]:
                    raise ValueError("Malformed original argument bytes")
            checked = []
            for candidate in candidates:
                module_id = candidate["module_id"]
                if type(module_id) is not int or module_id < 0:
                    raise ValueError("Invalid original module identity")
                path = capture / f"module-{pid}-{module_id}.cubin"
                if Path(candidate["file"]).resolve() != path:
                    raise ValueError("Original cubin is outside this capture")
                digest, sections = decode(path)
                if digest != candidate["sha256"] or ".text." + name not in sections:
                    raise ValueError("Original cubin hash or entry changed")
                layout = [list(p) for p in inventory.parameter_layout(sections, name)]
                if (layout != candidate["parameter_layout"]
                        or layout != [[p["index"], p["offset"], p["size"]] for p in parameters]):
                    raise ValueError("Original argument ABI disagrees with launch")
                checked.append((digest, path, sections, layout))
            proof = dict(kind="observed_module", runtime_module_observed=True)
            if not bound:
                check_inventory()
                if len({p for _, p, _, _ in checked}) != len(checked):
                    raise ValueError("Repeated saved module candidate")
                if {p for _, p, _, _ in checked} != defining_files(pid, name):
                    raise ValueError("Saved module candidate inventory changed")
                if len(checked) == 1:
                    proof = dict(kind="unique_saved_entry", runtime_module_observed=False)
                else:
                    fingerprints = []
                    for _, path, sections, _ in checked:
                        if (path, name) not in identities:
                            identities[path, name] = fingerprint(path, name, sections=sections)
                        fingerprints.append(identities[path, name])
                    if not all(f["supported"] for f in fingerprints) or len({f["sha256"] for f in fingerprints}) != 1:
                        excluded += 1; continue
                    proof = dict(kind="equivalent_entries", runtime_module_observed=False,
                                 entry_sha256=fingerprints[0]["sha256"])
                proof["candidate_module_sha256s"] = sorted({d for d, _, _, _ in checked})
                proof["capture_summary_sha256"] = inventory_summary
            digest, path, _, layout = min(checked, key=lambda item: (item[0], str(item[1])))
            identity = digest, name
            if identity not in entries:
                role = "vllm_" + hashlib.sha256((digest + "\0" + name).encode()).hexdigest()[:16]
                entries[identity] = dict(role=role, entry=name, path=str(path),
                    provenance=dict(source=str(path), sha256=digest,
                                    report=str(report.resolve()), report_sha256=report_sha,
                                    parameter_layout=layout,
                                    selection_proof=proof,
                                    boundary="original entry/ABI with explicit selection proof; no numeric or model qualification"))
            accepted += 1
            proofs[proof["kind"]] = proofs.get(proof["kind"], 0) + 1
    if not entries:
        raise ValueError("No verified production entry to admit")
    return sorted(entries.values(), key=lambda e: e["role"]), dict(
        accepted_launches=accepted, excluded_launches=excluded, entries=len(entries),
        selection_proofs=proofs, entry_inference_enabled=infer_entries,
        complete_schedule=False, external_imports_qualified=False,
        report=str(report.resolve()), report_sha256=report_sha,
        boundary="Partial observed-entry library; unresolved launches are excluded. "
                 "Captured argument values are verification evidence only and are not packed. "
                 "Owner-provided original device imports remain required. "
                 "Unique/equivalent source selections do not assert observed runtime module handles. "
                 "No complete schedule, numeric, native execution or performance qualification.")


def prepare(capture, report, output, *, infer_entries=False):
    entries, evidence = collect(capture, report, infer_entries=infer_entries)
    manifest = pack(entries, output)
    with (Path(output) / manifest["payload"]["file"]).open("rb") as stream:
        for program in manifest["programs"]:
            stream.seek(program["offset"])
            if hashlib.sha256(stream.read(program["bytes"])).hexdigest() != program["provenance"]["sha256"]:
                raise ValueError("Packed ELF bytes changed after admission")
    evidence.update(format="modelos-vllm-entry-library-v1", programs="programs.json")
    (Path(output) / "vllm-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return manifest, evidence
