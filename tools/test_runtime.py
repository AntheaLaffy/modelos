# SPDX-License-Identifier: MIT
"""Executable ABI discovery and source-local unit discovery contracts."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.runtime import exports, partial_link, unit_inputs, python_suite, crate_manifest


class RuntimeDiscovery(unittest.TestCase):
    def test_new_exports_survive_and_preexisting_component_is_not_duplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, source in {
                "core": "int mos_existing(void){return 7;}",
                "role": "int mos_existing(void){return 7;} int mos_new_module(void){return 9;} int helper(void){return 3;}",
            }.items():
                (root / f"{name}.c").write_text(source)
                subprocess.run(["cc", "-c", "-ffunction-sections", "-fdata-sections",
                                str(root / f"{name}.c"), "-o", str(root / f"{name}.o")], check=True)
                subprocess.run(["ar", "rcs", str(root / f"{name}.a"),
                                str(root / f"{name}.o")], check=True)
            partial_link([root / "core.a"], root / "core-linked.o", nm="nm", linker="ld")
            roots = partial_link([root / "role.a"], root / "role-linked.o",
                                 provided_by=[root / "core-linked.o"], nm="nm", linker="ld")
            self.assertEqual(roots, ["mos_new_module"])
            self.assertEqual(exports([root / "role-linked.o"], "nm"), {"mos_new_module"})
            (root / "main.c").write_text(
                "extern int mos_existing(void),mos_new_module(void);"
                "int main(void){return mos_existing()!=7||mos_new_module()!=9;}")
            subprocess.run(["cc", str(root / "main.c"), str(root / "core-linked.o"),
                            str(root / "role-linked.o"), "-o", str(root / "check")], check=True)
            subprocess.run([str(root / "check")], check=True)

    def test_adjacent_module_tests_and_crate_features_follow_directory_moves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            package = root / "os/image"
            package.mkdir(parents=True)
            (package / "Cargo.toml").write_text(
                '[package]\nname="model-image"\nversion="0.1.0"\n'
                '[lib]\npath="lib.rs"\n'
                '[package.metadata.modelos]\nunit-features=["device"]\n')
            (package / "lib.rs").write_text("")
            (package / "value.py").write_text("VALUE = 9")
            (package / "test_activation.py").write_text(
                "import unittest\nfrom .value import VALUE\n"
                "class Activated(unittest.TestCase):\n"
                " def test_ready(self): self.assertEqual(VALUE, 9)\n")
            boot = root / "os/boot"
            boot.mkdir()
            (boot / "Cargo.toml").write_text(
                '[package]\nname="boot"\nversion="0.1.0"\n'
                '[lib]\npath="entry.rs"\ncrate-type=["staticlib"]\n')
            (root / ".gitignore").write_text("target/\n")
            target = package / "target"
            target.mkdir()
            (target / "test_generated.py").write_text("")
            self.assertEqual(crate_manifest(root, "model-image"), package / "Cargo.toml")
            crates, modules = unit_inputs(root)
            self.assertEqual(crates, [dict(path="os/image", features=["device"])])
            self.assertEqual(modules, ["os/image/test_activation.py"])
            result = unittest.TestResult()
            python_suite(root, modules).run(result)
            self.assertEqual(result.testsRun, 1)
            self.assertEqual(result.errors, [])
            self.assertEqual(result.failures, [])
            package.rename(root / "os/model_image")
            self.assertEqual(crate_manifest(root, "model-image"), root / "os/model_image/Cargo.toml")
            crates, modules = unit_inputs(root)
            self.assertEqual(crates[0]["path"], "os/model_image")
            self.assertEqual(modules, ["os/model_image/test_activation.py"])


if __name__ == "__main__":
    unittest.main()
