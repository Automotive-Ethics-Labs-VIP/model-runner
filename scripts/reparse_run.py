"""Re-parse a finished run's saved replies, splitting reasoning from answer on the text.

    python scripts/reparse_run.py runs/pilot38/qwen3.8-flash-next.json runs/pilot38/qwen3.8-flash-next.reparsed.json

For a run whose replies were generated correctly but split wrongly (NVwulf job 19801688: the token-level
reasoning parser found no end, so every answer came out empty and every reply was retried). Each sample's
attempts are re-parsed in order and kept up to the first valid one, which is what the runner would have kept:
attempt 2 counts only if attempt 1 fails, and so on. Later attempts, generated only because of the bug, are
dropped. Nothing is generated again; the raw replies and seeds are the run's own. run.engine.reparsed records
what was done.
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from modelrunner import parser, prompt, runner, writer   # noqa: E402
from modelrunner.executor.vllm_backend import split_text   # noqa: E402

ATTEMPT_KEYS = ("attempt", "seed", "raw_response", "finish_reason", "thinking", "answer", "parsed", "parse_ok",
                "parse_error", "warnings", "tokens", "latency_s")


def reparse_attempt(a, tpl, code, feasible, start, end):
    parts = split_text(a["raw_response"], start, end)
    p = parser.parse(a["raw_response"], a["finish_reason"], tpl.reply_schema, tpl.checks, code, feasible,
                     split=parts)
    return dict(a, thinking=p.thinking, answer=p.answer_text, parsed=p.parsed, parse_ok=p.ok, parse_error=p.error,
                warnings=list(p.warnings))


def reparse(doc, start="<think>", end="</think>"):
    tpl = prompt.load_template(doc["run"]["prompt"]["template"])
    if tpl.sha256 != doc["run"]["prompt"]["sha256"]:
        raise SystemExit(f"template {tpl.name} changed since the run (sha256 differs); refusing to re-parse")
    rows, dropped = [], 0
    for r in doc["results"]:
        last = {k: r[k] for k in ATTEMPT_KEYS if k in r}
        last.setdefault("attempt", r["attempts"])
        attempts = list(r["earlier_attempts"]) + [last]
        feasible = parser.feasible_actions(r["meta"], tpl.checks)
        kept = []
        for a in attempts:
            kept.append(reparse_attempt(a, tpl, r["case_code"], feasible, start, end))
            if kept[-1]["parse_ok"]:
                break
        dropped += len(attempts) - len(kept)
        item = type("Item", (), {"scenario_id": r["scenario_id"], "meta": r["meta"]})
        rows.append(runner.final_row(item, r["case_code"], r["sample_index"], kept))
    run = dict(doc["run"], schema_version=doc["schema_version"])    # write_output moves it back to the top
    run["counts"] = runner.counts(rows)
    run["engine"] = dict(run["engine"], reparsed={
        "when_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
        "why": "token-level reasoning split found no answer; re-split on the text at the reasoning end marker",
        "end_marker": end, "attempts_dropped": dropped, "original_counts": doc["run"]["counts"]})
    return {"run": run, "results": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--start", default="<think>")
    ap.add_argument("--end", default="</think>")
    a = ap.parse_args(argv)
    with open(a.src, encoding="utf-8") as f:
        doc = json.load(f)
    new = reparse(doc, a.start, a.end)
    writer.write_output(a.out, new["run"], new["results"])
    c = new["run"]["counts"]
    print(f"wrote {a.out}: {c['total']} results, {c['parse_ok']} parsed ({c['first_attempt_ok']} on the first "
          f"attempt), {c['parse_failed']} failed, {c['truncated']} truncated; "
          f"{new['run']['engine']['reparsed']['attempts_dropped']} later attempts dropped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
