"""Run the test suites: the Rust unit tests, the Python checks, and the VM jobs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths
from tools.arch.encoder import compiler
from tools.runtime import python_suite, unit_inputs
from eval.result import record, save

ROOT = Path(__file__).resolve().parents[1]


def unit(args):
    """Every Rust test target, then Python framework checks, with one outcome."""
    output = args.output
    if output is None:
        paths["results"].mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="unit-", dir=paths["results"]))
    output.mkdir(parents=True, exist_ok=True)
    crates, modules = unit_inputs(ROOT)
    result = record(
        "unit",
        boundary="Rust contracts and Python checks; no VM",
        configuration={"manifests": [crate["path"] for crate in crates],
                       "python_tests": modules},
    )
    os.environ["MODELOS_ARCH_COMPILER"] = compiler()
    rust_passed = True
    for crate in crates:
        features = ["--features", ",".join(crate["features"])] if crate["features"] else []
        command = ["cargo", "test", "--manifest-path", str(ROOT / crate["path"] / "Cargo.toml"), *features]
        # Image readers retain their leases only while reading metadata.
        rust_passed &= subprocess.run([*command, "--lib", "--tests", "--no-fail-fast"]).returncode == 0
        rust_passed &= subprocess.run([*command, "--doc", "--no-fail-fast"]).returncode == 0
    # One file, discovered by the same rule as the crates: a Python check sits
    # beside the code it checks.
    suite = python_suite(ROOT, [m for m in modules if m.endswith("test_framework.py")])
    outcome = unittest.TextTestRunner(verbosity=1).run(suite)
    result["passed"] = rust_passed and outcome.wasSuccessful()
    result["tests"] = suite.countTestCases()
    save(output / "unit.json", result)
    return 0 if result["passed"] else 1


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", default="unit",
                        choices=["unit","boot","cpu","gpu","perf","smoke"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--build", type=Path, default=paths["build"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--loss", type=float, default=0)
    parser.add_argument("--dry-run",action="store_true",help="Describe a focused boot diagnostic without submitting it")
    # The modes are the boot entry's own table, imported rather than repeated:
    # a mode a lane adds there is a mode this entry offers, and no second list
    # can disagree with it.
    from eval.boot import MODES
    parser.add_argument("--mode",default="control",choices=sorted(MODES),
                        help="For boot only: what the run waits for and what it claims")
    parser.add_argument("--gpu-bootstrap",dest="mode",action="store_const",const="gpu-bootstrap",
                        help="For boot only: alias of --mode gpu-bootstrap")
    parser.add_argument("--native-image",dest="mode",action="store_const",const="native-image",
                        help="For boot only: alias of --mode native-image")
    parser.add_argument("--case", dest="case_id", action="append",
                        help="For native-request/placement: original reference case_id; repeat to cycle cases across a cohort")
    parser.add_argument("--request-file",type=Path,
                        help="Functional input_ids/output_tokens: a graph-prefill case, or native model/requests; no numerical reference")
    parser.add_argument("--requests", type=int, help="Native-request cohort size; defaults to one per selected original case")
    parser.add_argument('--reactivated-case',
                        help='For native-placement: after the pressure cohort and real park/reactivate, flush cached lookup and run this unchanged original case once at B1')
    parser.add_argument("--reference",type=Path,
                        help="Original reference: native request/placement selects its model; graph-prefill uses its exact input_ids/output_ids")
    parser.add_argument('--observe-owner', action='store_true',
                        help='For native request/placement: read-only BSP/stack samples until first SSE; diagnostic only')
    parser.add_argument('--policy-object', type=Path,
                        help='For graph-prefill: attach an existing policy object to Flash before its functional request')
    args = parser.parse_args(argv)
    if args.policy_object is not None and (args.suite!='boot' or args.mode!='graph-prefill'):
        parser.error('--policy-object selects the policy for a graph-prefill functional request')
    if args.observe_owner and (args.suite!='boot' or args.mode not in ('native-request','native-placement')):
        parser.error('--observe-owner requires test boot --mode native-request or native-placement')
    if args.request_file is not None and (args.suite!='boot' or args.mode not in ('native-request','native-placement','graph-prefill')):
        parser.error('--request-file selects functional native requests or graph-prefill in the boot suite')
    if args.reference is not None and (args.suite!="boot" or args.mode not in ("native-request","native-placement","graph-prefill")):
        parser.error("--reference requires test boot --mode native-request, native-placement or graph-prefill")
    if args.case_id is not None and (args.suite != "boot" or args.mode not in ("native-request", "native-placement")):
        parser.error("--case requires test boot --mode native-request or native-placement")
    if args.suite=="boot":
        # `test boot` and `test cpu` are the same entry and the same
        # controller: a boot is a suite, its mode comes from `eval.boot`'s one
        # table, and both go through `eval.job.submit`.
        if args.config is not None or args.build.resolve()!=paths["build"].resolve():parser.error("boot uses the one canonical build, with no benchmark config")
        if args.dry_run:
            from eval.boot import inputs as boot_inputs
            import json
            print(json.dumps(boot_inputs(args.mode, case_id=args.case_id, reference=args.reference, observe_owner=args.observe_owner, requests=args.requests, request_file=args.request_file, reactivated_case=args.reactivated_case, policy_object=args.policy_object),indent=2));return 0
        from eval.job import submit
        return submit(args.output or Path("auto"), "boot", args.wait,
                      build_dir=args.build, mode=args.mode, case_id=args.case_id, reference=args.reference, observe_owner=args.observe_owner, requests=args.requests, request_file=args.request_file, reactivated_case=args.reactivated_case, policy_object=args.policy_object)

    if args.mode!="control":parser.error("--mode selects a functional boot diagnostic; other suites have their own")
    if args.dry_run:parser.error("--dry-run here describes the focused boot diagnostic; bench run has its own dry-run")
    if args.suite == "unit":
        return unit(args)
    if args.suite == "smoke":
        if args.config is not None:
            parser.error("smoke runs its own scene; drop --config")
        command = [str(ROOT / "modelos"), "bench", "run", "smoke-head-128",
                   "--build", str(args.build)]
        if args.output:
            command += ["--output", str(args.output)]
        if args.wait:
            command.append("--wait")
        return subprocess.call(command, cwd=ROOT)
    from eval.job import submit

    return submit(args.output or Path("auto"), args.suite, args.wait,
                  build_dir=args.build, config=args.config, loss=args.loss)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
