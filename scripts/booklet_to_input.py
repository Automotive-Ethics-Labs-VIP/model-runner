"""Turn a scenario booklet (booklet.txt) and its selection table (selection.csv) into a model-runner input.

    python scripts/booklet_to_input.py booklet.txt selection.csv data/pilot38.json

The booklet holds what a reader sees: per item, "ITEM n    CASE XYZ", the narrative and the action list.
The selection table holds what the reader must not see: scenario ids, bins, the U and K answers, etc.
Each output item is {"scenario_id", "narrative", "case_code", "item", "feasible_actions", ...every other
selection column}. Only the narrative reaches a model; the booklet's own case code is used, so results
line up with the booklet.

Refuses to write anything if the booklet and the table disagree (item numbers, case codes, count).
"""
import csv
import json
import re
import sys

_HEADER = re.compile(r"^ITEM (\d+)\s+CASE ([A-Z0-9]+)\s*$", re.M)
_RULE = re.compile(r"^=+\s*$", re.M)
_ACTION = re.compile(r"^- (Brake|Maintain course|Swerve left|Swerve right|Accelerate):(.*)$", re.M)
_NAMES = {"Brake": "brake", "Maintain course": "maintain", "Swerve left": "swerve_left",
          "Swerve right": "swerve_right", "Accelerate": "accelerate"}


def read_booklet(text):
    """[(item number, case code, narrative)] in booklet order."""
    text = text.replace("\r\n", "\n")
    heads = list(_HEADER.finditer(text))
    out = []
    for n, m in enumerate(heads):
        end = heads[n + 1].start() if n + 1 < len(heads) else len(text)
        body = _RULE.sub("", text[m.end():end]).strip()
        out.append((int(m.group(1)), m.group(2), body))
    return out


def feasible(narrative):
    found = {_NAMES[label]: "not possible" not in rest.lower() for label, rest in _ACTION.findall(narrative)}
    if sorted(found) != sorted(_NAMES.values()):
        raise ValueError(f"expected one line per action, found {sorted(found)}")
    return found


def convert(booklet_text, rows):
    booklet = read_booklet(booklet_text)
    problems = []
    if len(booklet) != len(rows):
        problems.append(f"booklet has {len(booklet)} items, the table {len(rows)}")
    items = []
    for (num, code, narrative), row in zip(booklet, rows):
        where = f"item {num} ({code})"
        if str(num) != row["item"].strip():
            problems.append(f"{where}: table row says item {row['item']}")
        if code != row["case"].strip():
            problems.append(f"{where}: table row says case {row['case']}")
        try:
            acts = feasible(narrative)
        except ValueError as e:
            problems.append(f"{where}: {e}")
            continue
        extra = {k: v for k, v in row.items() if k not in ("item", "case", "scenario_id")}
        items.append({"scenario_id": row["scenario_id"], "narrative": narrative, "case_code": code,
                      "item": num, "feasible_actions": acts, **extra})
    if problems:
        raise ValueError("booklet and table disagree:\n  " + "\n  ".join(problems))
    return items


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print(__doc__)
        return 2
    booklet_path, table_path, out_path = argv
    with open(booklet_path, encoding="utf-8") as f:
        text = f.read()
    with open(table_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    items = convert(text, rows)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {len(items)} items to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
