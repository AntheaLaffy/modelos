"""CPU ELF metadata tests; fixtures contain no GPU instructions."""
import copy
import json
from pathlib import Path
from tools.paths import receipt_path
import struct
import tempfile
import unittest
from unittest.mock import patch

from kernels.capture.recording.entry_identity import fingerprint
from kernels.capture.image import entry_library


def metadata_fixture(root, *, label="internal-a", shift=0, external=False, addend=0):
    # An inert header and in-memory section records exercise symbol references.
    # No compiler, GPU code or executable fixture is involved.
    header = bytearray(64); header[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", header, 16, 2, 190, 1)
    struct.pack_into("<I", header, 48, 120 << 8)
    path = root / (label + str(shift) + ".metadata"); path.write_bytes(header)
    strings = b"\0original\0bank\0" + label.encode() + b"\0"
    text = b"HOST METADATA ONLY: NOT GPU INSTRUCTIONS"
    symbols = bytes(24 * (shift + 1))
    symbols += struct.pack("<IBBHQQ", 1, 18, 0, 3, 0, len(text))
    symbols += struct.pack("<IBBHQQ", 10, 3, 0, 4, 0, 32)
    symbols += struct.pack("<IBBHQQ", 15, 1, 0, 0 if external else 6, 0, 4)
    kernel, bank, value = shift + 1, shift + 2, shift + 3
    def section(index, kind, data, *, flags=0, link=0, info=0, size=0):
        return dict(index=index, bytes=len(data), data=data,
                    header=(0,kind,flags,0,0,len(data),link,info,8,size))
    sections = {
        ".strtab": section(1,3,strings),
        ".symtab": section(2,2,symbols,link=1,size=24),
        ".text.original": section(3,1,text,flags=6),
        ".nv.constant0.original": section(4,1,bytes(32),flags=2),
        ".nv.constant4": section(5,1,bytes(8),flags=2),
        ".nv.global": section(6,1,b"abcd",flags=3),
        ".nv.info.original": section(7,0x70000000,struct.pack("<BBHIHH",4,0x0a,8,bank,0,8),link=2),
        ".rela.nv.constant4": section(8,4,struct.pack("<QQq",0,(value<<32)|2,addend),link=2,info=5,size=24),
        ".nv.info": section(9,0x70000000,struct.pack("<BBHII",4,0x2f,8,kernel,32),link=2),
    }
    return path, sections


class EntryIdentity(unittest.TestCase):
    def test_symbol_indices_and_defined_labels_preserve_actual_referents(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            a,sa=metadata_fixture(root,label="internal-a")
            b,sb=metadata_fixture(root,label="internal-b",shift=3)
            fa=fingerprint(a,"original",sections=sa);fb=fingerprint(b,"original",sections=sb)
            self.assertTrue(fa["supported"]);self.assertEqual(fa,fb)
            # The identity is the normalized representation, compared directly
            # (operator quote 140: no digests of anything are kept).
            original=fingerprint(a,"original",sections=sa)["representation"]
            for name in (".text.original",".nv.global",".nv.constant0.original"):
                changed=copy.deepcopy(sa);changed[name]["data"]=b"x"+changed[name]["data"][1:]
                self.assertNotEqual(original,fingerprint(a,"original",sections=changed)["representation"])
            c,sc=metadata_fixture(root,label="internal-c",addend=8)
            self.assertNotEqual(original,fingerprint(c,"original",sections=sc)["representation"])
            c,sc=metadata_fixture(root,label="import-a",external=True)
            d,sd=metadata_fixture(root,label="import-b",external=True)
            self.assertNotEqual(fingerprint(c,"original",sections=sc)["representation"],
                                fingerprint(d,"original",sections=sd)["representation"])

    def test_unknown_attributes_and_wrong_banks_are_not_qualified(self):
        with tempfile.TemporaryDirectory() as directory:
            path,sections=metadata_fixture(Path(directory))
            sections[".nv.info"]["data"]+=struct.pack("<BBH",3,0x77,0)
            self.assertFalse(fingerprint(path,"original",sections=sections)["supported"])
            path,sections=metadata_fixture(Path(directory))
            sections[".nv.info.original"]["data"]=struct.pack("<BBHIHH",4,0x0a,8,1,0,8)
            with self.assertRaisesRegex(ValueError,"another section"):
                fingerprint(path,"original",sections=sections)
            sections[".nv.info.original"]["data"]=b"\x04"
            with self.assertRaisesRegex(ValueError,"Truncated"):
                fingerprint(path,"original",sections=sections)

    def test_opt_in_source_proofs_recheck_the_complete_saved_candidate_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);capture=root/"capture";capture.mkdir()
            source=capture/"module-11-42.cubin";source.write_bytes(b"\x7fELFhost metadata, no GPU instructions")
            layout=[[0,0,8]]
            candidate=dict(module_id=42,file=str(source),parameter_layout=layout)
            kernel=dict(pid=11,name="original",grid=[1,1,1],block=[32,1,1],dynamic_shared=0,
                arguments_match_observed_entry=False,loaded_module_candidates=[candidate],
                provenance=dict(status="launch_observed",observed_module_ids=[],launch=dict(pid=11,name="original",
                    grid=[1,1,1],block=[32,1,1],dynamic_shared=0,parameters=[dict(index=0,offset=0,size=8,hex="0000000042000000")])))
            data=dict(mutations=0,gaps=0,executions=[dict(pid=11,kernels=[kernel])])
            report=root/"report.json"
            def save():report.write_text(json.dumps(data))
            def inventory_receipt(count):
                (root/"capture-summary.json").write_text(json.dumps(dict(job_pass=True,events=dict(module=count),
                    modules_unsaved=0,parse_errors=0,activity_records_dropped=0,observer_issue_examples=[])))
            inventory_receipt(1)
            save()
            with patch.object(entry_library.inventory,"elf_sections",return_value=({".text.original":{}},[])), \
                 patch.object(entry_library.inventory,"parameter_layout",return_value=layout):
                with self.assertRaisesRegex(ValueError,"No verified"):entry_library.collect(capture,report)
                for invalid in (1,"yes",None):
                    with self.assertRaisesRegex(ValueError,"boolean"):
                        entry_library.collect(capture,report,infer_entries=invalid)
                entries,evidence=entry_library.collect(capture,report,infer_entries=True)
                self.assertEqual(evidence["selection_proofs"],{"unique_saved_entry":1})
                self.assertFalse(entries[0]["provenance"]["selection_proof"]["runtime_module_observed"])
                second=capture/"module-11-43.cubin";second.write_bytes(b"\x7fELFdifferent host metadata, no GPU instructions")
                with self.assertRaisesRegex(ValueError,"inventory changed"):
                    entry_library.collect(capture,report,infer_entries=True)
                inventory_receipt(2)
                with self.assertRaisesRegex(ValueError,"inventory changed"):
                    entry_library.collect(capture,report,infer_entries=True)
                kernel["loaded_module_candidates"].append(dict(candidate,module_id=43,file=str(second)));save()
                same=dict(supported=True,representation=dict(bytes="same-referents"))
                with patch.object(entry_library,"fingerprint",return_value=same):
                    entries,evidence=entry_library.collect(capture,report,infer_entries=True)
                    self.assertEqual(evidence["selection_proofs"],{"equivalent_entries":1})
                    # The proof names both saved modules, which is what a
                    # reader re-checks; no digest stands in for them.
                    self.assertEqual(len(entries[0]["provenance"]["selection_proof"]["candidate_modules"]),2)
                with patch.object(entry_library,"fingerprint",side_effect=[
                        dict(supported=True,representation=dict(bytes="one")),
                        dict(supported=True,representation=dict(bytes="two"))]):
                    with self.assertRaisesRegex(ValueError,"No verified"):
                        entry_library.collect(capture,report,infer_entries=True)
                with patch.object(entry_library,"fingerprint",return_value=dict(supported=False,representation=dict(bytes="same-referents"))):
                    with self.assertRaisesRegex(ValueError,"No verified"):
                        entry_library.collect(capture,report,infer_entries=True)

    def test_actual_decode_and_prefill_source_selections_keep_distinct_proof_kinds(self):
        job=receipt_path("/workspaces/modelos/jobs/core-qwen8b-dev-vllm-capture-r7")
        if not (job/"entry-identity-r1.json").is_file():
            self.skipTest("external r7 evidence absent; portable metadata tests still run")
        for name,counts in [("provenance-r2.json",{"observed_module":578,"unique_saved_entry":216,"equivalent_entries":72}),
                            ("prefill-provenance-r1.json",{"observed_module":338,"unique_saved_entry":41})]:
            with tempfile.TemporaryDirectory() as directory:
                manifest,evidence=entry_library.prepare(job/"kernel-capture",job/name,Path(directory)/"bank",infer_entries=True)
                self.assertEqual(evidence["selection_proofs"],counts)
                self.assertEqual(evidence["accepted_launches"],sum(counts.values()));self.assertEqual(evidence["excluded_launches"],0)
                self.assertFalse(evidence["complete_schedule"]);self.assertFalse(evidence["external_imports_qualified"])
                for program in manifest["programs"]:
                    proof=program["provenance"]["selection_proof"]
                    self.assertEqual(proof["runtime_module_observed"],proof["kind"]=="observed_module")
