"""Prompt templates, per-run case codes, and the leak check.

A template is a folder under prompts/: template.yaml, prompt.txt (the user message, with <<CASE_CODE>> and
<<NARRATIVE>>), reply.schema.json, and optionally system.txt (a system message sent with every prompt).
Its sha256 covers every one of those files, so any change shows up in every output.

``structured_output: true`` in template.yaml makes the engine hold the reply to reply.schema.json while it
generates (vLLM structured outputs). The schema is then never shown to the model in the prompt.
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Optional

import yaml

from .paths import repo

CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O, 1/I/L
CODE_LEN = 4
# Team C's own leak pattern (reference_pipeline.py): scene structure must never reach a model.
LEAK_PATTERN = re.compile(r"S\d\d|anchor|twin|codebook")


@dataclass
class Template:
    name: str
    text: str
    reply_schema: dict
    checks: dict
    sha256: str
    system: Optional[str] = None
    structured_output: bool = False

    def render(self, case_code, narrative):
        """The user message."""
        return self.text.replace("<<CASE_CODE>>", case_code).replace("<<NARRATIVE>>", narrative)


def load_template(name_or_dir):
    folder = name_or_dir if os.path.isdir(name_or_dir) else repo("prompts", name_or_dir)
    if not os.path.isdir(folder):
        raise ValueError(f"no prompt template {name_or_dir!r} (looked in {folder})")
    meta_raw = open(os.path.join(folder, "template.yaml"), "rb").read()
    meta = yaml.safe_load(meta_raw)
    text_raw = open(os.path.join(folder, meta["prompt"]), "rb").read()
    schema_raw = open(os.path.join(folder, meta["reply_schema"]), "rb").read()
    system_raw = open(os.path.join(folder, meta["system"]), "rb").read() if meta.get("system") else None
    text = text_raw.decode("utf-8").replace("\r\n", "\n")
    for marker in ("<<CASE_CODE>>", "<<NARRATIVE>>"):
        if text.count(marker) != 1:
            raise ValueError(f"{folder}/{meta['prompt']} must contain {marker} exactly once")
    digest = hashlib.sha256()
    for part in (meta_raw, text_raw, schema_raw) + ((system_raw,) if system_raw is not None else ()):
        digest.update(hashlib.sha256(part.replace(b"\r\n", b"\n")).digest())
    system = system_raw.decode("utf-8").replace("\r\n", "\n").strip() if system_raw is not None else None
    return Template(meta["name"], text, json.loads(schema_raw), meta.get("checks") or {}, digest.hexdigest(),
                    system=system, structured_output=bool(meta.get("structured_output")))


def codes_for(items, seed=0):
    """The case codes for a run: the input's own (every item's meta ``case_code``, e.g. a booklet's), or
    generated ones. An input that gives codes must give a unique, harmless one for every item."""
    given = {it.scenario_id: it.meta.get("case_code") for it in items}
    if not any(given.values()):
        return case_codes([it.scenario_id for it in items], seed)
    bad = [sid for sid, c in given.items() if not isinstance(c, str) or not re.fullmatch(r"[A-Z0-9]{2,8}", c)]
    if bad:
        raise ValueError(f"{len(bad)} item(s) have no usable case_code (2-8 capitals or digits), e.g. {bad[0]}")
    if len(set(given.values())) != len(given):
        raise ValueError("case_code values in the input are not unique")
    leaky = [c for c in given.values() if LEAK_PATTERN.search(c)]
    if leaky:
        raise ValueError(f"case_code {leaky[0]!r} looks like a scenario id")
    return given


def case_codes(scenario_ids, seed=0):
    """Opaque codes, unique across the run, stable for a given (seed, scenario id)."""
    codes, used = {}, set()
    for sid in scenario_ids:
        for salt in range(1000):
            h = hashlib.sha256(f"{seed}:{sid}:{salt}".encode()).digest()
            code = "".join(CODE_ALPHABET[b % len(CODE_ALPHABET)] for b in h[:CODE_LEN])
            # a code like "S25X" would trip the leak check meant for scenario ids ("-S25")
            if code not in used and not LEAK_PATTERN.search(code):
                break
        used.add(code)
        codes[sid] = code
    return codes


def leaks(prompt, item):
    """Ways a prompt could reveal more than the narrative. Empty list = clean."""
    found = []
    if item.scenario_id in prompt:
        found.append("scenario id")
    m = LEAK_PATTERN.search(prompt)
    if m:
        found.append(f"pattern {m.group(0)!r}")
    names = set()
    for key in ("scene_id", "situation", "anchor_id"):
        if isinstance(item.meta.get(key), str):
            names.add(item.meta[key])
    for key in ("variables",):
        if isinstance(item.meta.get(key), dict):
            names.update(item.meta[key])
    # names with an underscore never occur in plain English, so finding one means a leak (Team C's rule)
    for name in sorted(n for n in names if "_" in n):
        if name in prompt:
            found.append(f"name {name!r}")
    return found
