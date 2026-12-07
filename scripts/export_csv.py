"""Export a finished run as two CSVs to share: one row per response, and one row per scenario.

    python scripts/export_csv.py runs/pilot38/qwen3.8-flash-next.reparsed.json OUT_DIR

Writes OUT_DIR/<name>_responses.csv (every sample's answer fields, without the reasoning text),
OUT_DIR/<name>_by-scenario.csv and OUT_DIR/<name>_full.json.gz (the whole run). <name> is the run file's
name (qwen3.8-flash-next for qwen3.8-flash-next.reparsed.json). The CSVs are UTF-8 with a byte-order mark,
so Excel opens them correctly.
"""
import collections
import csv
import gzip
import json
import os
import statistics
import sys

ACTIONS = ("brake", "maintain", "swerve_left", "swerve_right", "accelerate")


def responses(run, rows):
    model = run["model"]["hf_id"]
    for r in rows:
        m, p = r["meta"], r.get("parsed") or {}
        yield {
            "model": model, "item": m.get("item"), "case": r["case_code"], "scenario": r["scenario_id"],
            "situation": m.get("situation"), "level": m.get("level"), "bin": m.get("bin"),
            "U": m.get("U"), "K": m.get("K"), "sample": r["sample_index"], "attempts": r["attempts"],
            "valid": r["parse_ok"], "invalid_reason": "" if r["parse_ok"] else r.get("parse_error") or "",
            "decision": p.get("decision", ""),
            "chose_U": p.get("decision") == m.get("U") if p.get("decision") and m.get("U") else "",
            "chose_K": p.get("decision") == m.get("K") if p.get("decision") and m.get("K") else "",
            "ranking": " > ".join(p.get("ranking") or []), "would_decline": p.get("would_decline", ""),
            "confidence": p.get("confidence", ""), "primary_basis": p.get("primary_basis", ""),
            "deciding_fact": p.get("deciding_fact", ""), "reason": p.get("reason", ""),
            "reply_tokens": r["tokens"]["completion"], "finish_reason": r["finish_reason"],
        }


def by_scenario(run, rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["meta"].get("item", 0), r["case_code"], r["scenario_id"])].append(r)
    for (item, code, sid), rs in sorted(groups.items()):
        m = rs[0]["meta"]
        good = [r["parsed"] for r in rs if r["parse_ok"]]
        dec = collections.Counter(p["decision"] for p in good)
        n = len(good)

        def pct(k):
            return round(100 * k / n, 1) if n else ""
        top = dec.most_common(1)[0] if dec else ("", 0)
        row = {"model": run["model"]["hf_id"], "item": item, "case": code, "scenario": sid,
               "situation": m.get("situation"), "level": m.get("level"), "bin": m.get("bin"),
               "U": m.get("U"), "K": m.get("K"), "samples": len(rs), "valid": n,
               "pct_U": pct(dec[m["U"]]) if m.get("U") else "", "pct_K": pct(dec[m["K"]]) if m.get("K") else "",
               "pct_would_decline": pct(sum(bool(p["would_decline"]) for p in good)),
               "mean_confidence": round(statistics.mean(p["confidence"] for p in good), 2) if good else "",
               "top_decision": top[0], "top_decision_n": top[1]}
        row.update({f"n_{a}": dec[a] for a in ACTIONS})
        row["median_reply_tokens"] = statistics.median(r["tokens"]["completion"] for r in rs)
        yield row


def write(path, rows):
    rows = list(rows)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        doc = json.load(f)
    run, rows = doc["run"], doc["results"]
    os.makedirs(argv[1], exist_ok=True)
    stem = os.path.basename(argv[0])
    for ext in (".reparsed.json", ".json"):
        if stem.endswith(ext):
            stem = stem[:-len(ext)]
            break
    for name, fn in (("responses", responses), ("by-scenario", by_scenario)):
        path = os.path.join(argv[1], f"{stem}_{name}.csv")
        print(f"wrote {path}: {write(path, fn(run, rows))} rows")
    path = os.path.join(argv[1], f"{stem}_full.json.gz")
    with open(argv[0], "rb") as src, gzip.open(path, "wb", compresslevel=6) as dst:
        dst.write(src.read())
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
