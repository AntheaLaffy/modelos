# os/server

The one HTTP server inside the Image: connection storage, admission, the
`/generate` routes, control endpoints, and the text path they call.

| File | What it does |
|---|---|
| `http-owner.c` | The owner loop's HTTP half. Owns fixed connection storage,
  admission, `/generate[/<instance>]`, the `/modelos/control/*` endpoints,
  publication and idle. |
| `text/` | The CPU text component: tokenizer/detokenizer, its bridge to the
  role, and the SSE serialization `/generate` writes. Built to an AOT object
  by `text/build.sh`. |

Both are compiled into every Image by `serve/build.py`, which names this
directory as `MODELOS_TEXT_SOURCE`. `text/README.md` covers the component's own
build and gates.

The two paths this directory replaces were `serve/core/http-owner.c` and
`serve/cpu-text/`; they were one server already, in two trees.