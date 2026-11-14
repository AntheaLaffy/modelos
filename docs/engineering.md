# ModelOS engineering form (quote 162)

Operator, quote 162: "代码能不能考虑一下如何设计一个比较好的工程形态? 包括项目也需要比较好的工程? 如何让添加模型bian容易, 性能优化也容易做? 词表上限 这种是不是莫名其妙的检查和 adhoc 的 check 是不是都要去检查一下删掉, 并且明令禁止出现一些软件工程的糟糕行为".

Only the coordinator edits this file. It says where the code is going; lanes move it there in small commits while the feature and paper work continues.

## Where the code stands (audit of 2026-11-08)

- 101,470 lines of live code in 472 files, laid out by the history of the lanes rather than by what the system is: `serve/core` holds the Step engine, the HTTP owner, 39 Python job runners and 63 files named after experiments; GPU code is spread over `gpu-native`, `gpu-l1`, `gpu`, `hw` and `engine`.
- 1,050 hard-coded `/workspaces/...` references in live code.
- Model facts in code. `151936`, Qwen's vocabulary size, sat in the tokenizer path and refused every Flash request. `serve/qwen.h` and `qwen_fp.c` exist, and 37 runtime files mention Qwen or Flash by name.
- Hundreds of limit and refusal sites in runtime code, for example 58 in `objects.rs` and 57 in `http-owner.c`, and 258 `panic`/`BUG`/`assert` stops.
- Per-run output committed beside source (`serve/net/results/*`), 2,143 files in `results/`, and 4,994 in `docs/` including copied source trees.

## Target layout

Named for what each part is. Nothing is named after a lane, a milestone or a run.

| Path | Holds |
|---|---|
| `modelos` | The one entry point: `build`, `test`, `perf`, `add-model`, `audit` |
| `os/boot`, `os/platform` | UEFI entry, memory map, cores |
| `os/dev/{gpu,nic,disk}` | Each device behind post and poll. `gpu` holds bring-up, page tables and native launch |
| `os/image` | Image, Programs, activation and binding of a model at run time |
| `os/mem` | Model objects and placement |
| `os/engine` | Request, Job, Step, Op, Instance registry, scheduling |
| `os/server` | HTTP, SSE, tokenizer host |
| `models/<architecture>` | How one architecture's Step graph is composed |
| `models/catalog/<model>.toml` | One model: source, tokenizer, quantization, placement defaults |
| `kernels/` | GPU program sources and the rule that builds them |
| `eval/` | Load generator, baselines, tables |
| `tests/` | `unit`, `cpu`, `gpu`, one framework |
| `experiments/<name>/` | Anything one-off, with a short README, deleted when its result is recorded |

Moves happen one directory per commit, after the code in that directory is clean. No big-bang rename while three lanes share the tree.

## Low coupling, one module per function (quotes 281 and 282)

The operator: "代码文件夹组织和低耦合也要做, 减少无意义的代码混乱或者模块重复, 确保设计良好合理".

- **One module per function.** Each function of the system has one implementation, in one directory. When two modules do the same job, one is merged into the other and the rest is deleted in the same change.
- **One public interface per module**, at the module's root (`mod.rs`, or one header for C kept from Linux). The module's README describes it. Other modules use only that interface, never its internal files.
- **Dependencies point one way:**
  - `os/engine` uses `os/image`, `os/mem` and `os/dev`;
  - `os/image` and `os/mem` use `os/dev`;
  - `os/dev` knows no model, Request or policy;
  - `os/engine/policy` reads observations and writes tables, and calls no mechanism directly.
- **No model or engine names under `os/`.** Model facts live in `models/`. Code taken from another engine is named for what it does, not for its source.
- **Each type has one owner module**, and every other module imports it from there.
- **No mutable state shared across modules.** A module's state is reached only through its interface.
- **An interface change is announced** in COORDINATION.md by the lane that owns the module.

## Adding a model

**Goal: a new model of a known architecture is one catalog file and one command, with no change to the OS, the engine, the server or the tests. A new architecture adds one directory under `models/`.**

- Everything about a model comes from the model itself: vocabulary size, special tokens, layer count, tensor names and shapes, quantization. The Image carries these facts and the runtime reads them from the Instance. No global constant, no `if qwen`.
- `./modelos add-model <source>` fetches the weights, writes the catalog entry, builds the Image and compiles the kernels. `./modelos test model <name>` serves it end to end.
- The kernels for a model are chosen by a table keyed on operation and shape, not by code per model.
- Proof that this works: Qwen3.8-27B and Qwen3.6-35B-A3B (quotes 151, 152) go in through this path and change no runtime file.

## Optimizing performance

**Goal: one change, one command, one table.**

- Every Op and Step reports through one counter path, so any run can be split into CPU compose, submission, GPU, moves, network and text.
- `./modelos perf --compare <a> <b> --shapes ...` builds both, runs them and writes one pair table. No per-experiment script.
- A kernel, batch or placement choice is a value in a table or the catalog, so trying another is a data change.
- Diagnostics live in `experiments/` or are deleted when the question is answered. They do not accumulate beside the runtime.

## Forbidden practice

These are banned outright (quote 162). They are enforced by each lane and reviewed by the coordinator, never by a new gate or pre-push check (quotes 142, 157).

1. **Ad hoc checks.** No limit, refusal or `panic` that does not protect memory safety at a trust boundary or a real hardware capacity. A check that exists because of one model, one test or one past bug is deleted. Limits are read from the model or the device, never written as literals.
2. **Model facts in code.** No vocabulary size, layer count, shape, tensor name or special token as a literal. No `if qwen` or `if flash`.
3. **Absolute paths in code.** One configuration names the roots. No `/workspaces/...` literals.
4. **Copies.** No second implementation of the same thing, no per-model or per-experiment copy of a file, no `-r2`, `-new` or `-old`.
5. **Dead code and fallbacks.** No commented-out code, no flag left after a migration, no path nothing calls. Git keeps history. The two GPU paths are a design decision (quote 137), not a fallback.
6. **Silent failure.** Every error is reported with what failed and why. Dropping a connection without a message, as the vocabulary bug did, is banned.
7. **One-off code among the runtime.** Job runners, probes and fixtures do not live in runtime directories.
8. **Generated output in source.** No results, logs, receipts or copied sources next to code.
9. **Test behaviour in the runtime.** No hooks, modes or checks that exist only so that a test can pass.
10. **Names from history.** No lane, milestone or run names (`m5`, `trim`, `strata-*`, `r3`) in file or symbol names. Name what it is.

`./modelos audit` prints a count for each of these and blocks nothing.

## Order of work

1. **Now, every lane, in its area:** delete ad hoc checks and model literals, starting with the runtime files with the most refusal sites. Quote 157 already applies.
2. **`core`, as part of item 3:** the model facts move into the Image and Instance, removing the Qwen-shaped singletons. Flash is the first model through.
3. **`perfaudit`:** the one counter path and the compare command; diagnostics out of `serve/gpu-native` and `serve/perf`.
4. **`uefi`:** one path configuration, `./modelos audit`, generated output out of the source tree, one-off runners out of `serve/core`, unused directories (`gpu-l1`, `multi` and others) removed if nothing uses them, then the directory moves.
