"""Output agreement between an engine's own tokens and the reference engine's.

The seventeenth audit (11-14) withdrew 47 Flash jobs whose generated text was garbled -- for example
`"# C++ `!!add!!_!!_!!_..." -- while their timings were still reported. A latency is only a latency if
the tokens behind it are the ones the model should produce, so every Flash results line now carries the
agreement of its output with the reference engine's for the same prompts.

Two numbers, both as proportions:

- `agreement_rate`: the fraction of comparable output tokens that equal the reference's at the same
  position. It is the plain measure of "did this engine produce the reference's tokens".
- `common_prefix`: the fraction of the reference's output length that both sides share from position 0.
  A decode that diverges at token 5 and then re-converges still reads as a long agreement rate but a short
  prefix, which is what a reader needs to tell a formatting difference from a wrong model.

Both sides must be token IDs: comparing detokenized text would hide tokenizer differences as agreement.
"""
import json
from pathlib import Path


def tokens_of(row):
    """The output token IDs of one request row, however its receipt holds them."""
    ids = row.get("output_ids")
    if isinstance(ids, list) and all(isinstance(t, int) for t in ids):
        return ids
    return None


def compare(left, right):
    """Agreement of two token lists: (agreement_rate, common_prefix_fraction, n)."""
    n = min(len(left), len(right))
    if not n:
        return None, None, 0
    same = sum(1 for a, b in zip(left, right) if a == b)
    prefix = 0
    while prefix < n and left[prefix] == right[prefix]:
        prefix += 1
    return same / n, prefix / len(right), n


def by_case(rows, key="case_id"):
    """Group request rows by the corpus case they answered."""
    grouped = {}
    for row in rows:
        ids = tokens_of(row)
        if ids is None or not row.get(key):
            continue
        grouped[row[key]] = ids
    return grouped


def from_observed(path, key="case_id"):
    """A ModelOS job's own request rows."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return by_case(rows, key)


def from_strata_receipt(path, corpus=None):
    """A Strata job's `http-matrix.json` (or the directory holding it), keyed by corpus case.

    The client sends the corpus in file order, one request per row, so record i answers the corpus's
    row i, and that row carries the `case_id` both engines' rows use. A job snapshots the corpus it
    sent in one of two forms, and both hold the same prompts in the same order (checked on
    `bench-strata-agent-1client-1795332917434832902`: its `http-prompts.json` cells are the 61 texts
    of `corpora/agent-swesmith-flash.jsonl`, identical and in order):

    - `corpus.jsonl`: one JSON object a line, `case_id` among its keys.
    - `http-prompts.json`: the prompts as the client sent them, `cells` one entry a client, with no
      `case_id`. Alignment is then by the prompt's own text against `corpus`, the run's corpus (a
      scene's `corpus`, or a list of its rows), which is the only identity the two sides share.

    Without either file the records still have token IDs but no shared identity, and a rate computed
    on a guessed alignment would be worse than none, so it returns nothing.
    """
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    matrix_path = path if path.is_file() else directory / "http-matrix.json"
    rows = strata_rows(matrix_path)
    corpus_path = directory / "corpus.jsonl"
    if corpus_path.is_file():
        cases = [json.loads(line) for line in corpus_path.read_text().splitlines() if line.strip()]
        return strata_by(cases, rows, key="case_id")
    prompts_path = directory / "http-prompts.json"
    if prompts_path.is_file() and corpus is not None:
        cases = (corpus if isinstance(corpus, list)
                 else [json.loads(line) for line in Path(corpus).read_text().splitlines() if line.strip()])
        by_text = {case.get("text"): case.get("case_id") for case in cases}
        prompts = strata_prompts(prompts_path)
        keyed = [dict(case_id=by_text.get(prompt.get("text")))
                 for prompt in prompts]
        return strata_by(keyed, rows, key="case_id")
    return {}


def strata_rows(matrix_path):
    """One engine row a request, in the order the client sent the prompts."""
    rows = []
    matrix = json.loads(Path(matrix_path).read_text())
    for cell in matrix if isinstance(matrix, list) else [matrix]:
        for record in ((cell.get("account") or {}).get("records") or []):
            for engine in record.get("engine") or []:
                rows.append(engine)
    return rows


def strata_prompts(path):
    """The prompts a Strata job sent, in send order: `cells` one entry a client."""
    cells = json.loads(Path(path).read_text()).get("cells") or []
    return [prompt for cell in cells for prompt in (cell if isinstance(cell, list) else [cell])]


def strata_by(cases, rows, key):
    """Align Strata's records with the corpus order its client used.

    Record i answered prompt i; `key` names what the corpus row carries to be identified by (`case_id`,
    or a prompt's `text` mapped to the case it belongs to).
    """
    grouped = {}
    for case, row in zip(cases, rows):
        ids = tokens_of(row)
        name = case.get(key)
        if ids is not None and name:
            grouped[name] = ids
    return grouped


def rate(left_rows, right_rows):
    """Pooled agreement over every case both sides answered.

    Pooled, not the mean of per-case rates: a long answer carries more evidence than a short one, and the
    reader is asking about the output, not about the cases.
    """
    total = same = 0
    prefixes = []
    pairs = 0
    per_case = []
    for case in sorted(set(left_rows) & set(right_rows)):
        a, b = left_rows[case], right_rows[case]
        agreement, prefix, n = compare(a, b)
        if agreement is None:
            continue
        pairs += 1
        total += n
        same += round(agreement * n)
        prefixes.append(prefix)
        per_case.append(dict(case_id=case, agreement=agreement, common_prefix=prefix, tokens=n))
    if not total:
        return None
    prefixes.sort()
    return dict(
        cases=pairs,
        tokens=total,
        agreement_rate=same / total,
        common_prefix_median=prefixes[len(prefixes) // 2],
        per_case=per_case,
    )