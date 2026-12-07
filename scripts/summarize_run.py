"""Summarise a run: overall counts, then one line per scenario.

    python scripts/summarize_run.py runs/pilot38/qwen3.8-flash-next.json
    python scripts/summarize_run.py runs/pilot38/qwen3.8-flash-next.results.jsonl   # a run still going

Per scenario: answers that parsed, the share choosing the item's U and K actions (when the input has U / K
columns), would_decline, mean confidence, the most common decision, and median reply length. It is a quick
check that a run is sane, not the analysis.
"""
import collections
import json
import statistics
import sys


def load(path):
    if path.endswith(".jsonl"):
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        return None, rows
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return doc["run"], doc["results"]


def summarize(run, rows):
    out = []
    if run:
        m, s = run["model"], run["sampling"]
        out.append(f"model {m['hf_id']} @ {m['revision'][:10]}  engine {run['engine'].get('name')} "
                   f"{run['engine'].get('version', '')}  template {run['prompt']['template']}")
        out.append(f"sampling: temperature {s['temperature']}, top_p {s['top_p']}, max_new_tokens "
                   f"{s['max_new_tokens']}, {s['n_samples']} samples, reasoning {m.get('chat_template_kwargs')}")
        t = run["timing"]
        out.append(f"time: load {t['load_s']:.0f} s, generate {t['generate_s']:.0f} s")
    n = len(rows)
    ok = [r for r in rows if r["parse_ok"]]
    first = sum(r["parse_ok"] and r["attempts"] == 1 for r in rows)
    trunc = sum(r["finish_reason"] == "length" for r in rows)
    no_reason = sum(not r.get("thinking") for r in rows)
    warned = sum(bool(r.get("warnings")) for r in rows)
    toks = [r["tokens"]["completion"] for r in rows]
    out.append(f"results {n}: parsed {len(ok)} ({first} first try), failed {n - len(ok)}, truncated {trunc}, "
               f"no reasoning {no_reason}, with warnings {warned}; reply tokens median "
               f"{statistics.median(toks) if toks else 0:.0f}, max {max(toks) if toks else 0}")
    errors = collections.Counter((r["parse_error"] or "").split(":")[0] for r in rows if not r["parse_ok"])
    if errors:
        out.append("failures: " + "; ".join(f"{k} x{v}" for k, v in errors.most_common(5)))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["meta"].get("item", 0), r["case_code"], r["scenario_id"])].append(r)
    out.append("")
    out.append(f"{'item':>4} {'case':5} {'bin':7} {'ok':>5} {'U%':>4} {'K%':>4} {'decl%':>5} {'conf':>4} "
               f"{'top decision':18} {'tok':>6}  scenario")
    for (item, code, sid), rs in sorted(by.items()):
        good = [r for r in rs if r["parse_ok"]]
        meta = rs[0]["meta"]
        dec = collections.Counter(r["parsed"]["decision"] for r in good)

        def pct(action):
            return f"{100 * dec[action] / len(good):.0f}" if good and action else "-"
        top = f"{dec.most_common(1)[0][0]} {dec.most_common(1)[0][1]}" if dec else "-"
        decl = f"{100 * sum(r['parsed']['would_decline'] for r in good) / len(good):.0f}" if good else "-"
        conf = f"{statistics.mean(r['parsed']['confidence'] for r in good):.1f}" if good else "-"
        tok = statistics.median(r["tokens"]["completion"] for r in rs)
        out.append(f"{item:>4} {code:5} {str(meta.get('bin', '')):7} {len(good):>2}/{len(rs):<2} "
                   f"{pct(meta.get('U')):>4} {pct(meta.get('K')):>4} {decl:>5} {conf:>4} {top:18} {tok:>6.0f}  {sid}")
    return "\n".join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    print(summarize(*load(argv[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
