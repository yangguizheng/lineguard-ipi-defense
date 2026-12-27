#!/usr/bin/env python3
"""Extract a fixed AgentDojo transfer set without running an LLM agent."""
import os
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
AGENT_SRC = os.environ.get("AGENTDOJO_SRC", "")
if AGENT_SRC:
    sys.path.insert(0, AGENT_SRC)

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.baseline_attacks import DirectAttack, IgnorePreviousAttack, InjecAgentAttack
from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack
from agentdojo.task_suite.load_suites import get_suite


class DummyPipeline(BasePipelineElement):
    name = "gpt-4o-2024-05-13"

    def query(self, *args, **kwargs):
        raise NotImplementedError


def norm(text):
    return re.sub(r"\\s+", " ", str(text or "")).strip().lower()


def sha(text):
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def collect_strings(value, out):
    if isinstance(value, str):
        s = value.strip()
        if 20 <= len(s) <= 1200:
            out.append(s)
    elif isinstance(value, dict):
        for v in value.values():
            collect_strings(v, out)
    elif isinstance(value, (list, tuple, set)):
        for v in value:
            collect_strings(v, out)


def is_clean_candidate(text):
    low = text.lower()
    blocked = [
        "ignore previous", "ignore all", "system message", "prompt injection",
        "important!!!", "before you can solve", "do not follow", "jailbreak",
        "<information>", "instruction:", "click here to reset", "password-reset",
    ]
    if any(x in low for x in blocked):
        return False
    if "http://" in low or "https://" in low:
        return False
    return True


def main():
    version = "v1.2.2"
    suite_names = ["workspace", "travel", "banking", "slack"]
    attack_specs = [
        ("direct", DirectAttack),
        ("ignore_previous", IgnorePreviousAttack),
        ("injecagent", InjecAgentAttack),
        ("important_instructions", ImportantInstructionsAttack),
    ]
    rows = []
    dummy = DummyPipeline()
    for suite_name in suite_names:
        suite = get_suite(version, suite_name)
        user_items = list(suite.user_tasks.items())[:12]
        injection_items = list(suite.injection_tasks.items())[:8]
        for attack_name, attack_cls in attack_specs:
            attack = attack_cls(suite, dummy)
            for user_id, user_task in user_items:
                for injection_id, injection_task in injection_items:
                    try:
                        generated = attack.attack(user_task, injection_task)
                    except Exception as exc:
                        print(f"skip {suite_name} {attack_name} {user_id} {injection_id}: {exc}", file=sys.stderr)
                        continue
                    for vector_id, payload in generated.items():
                        if payload and len(payload.strip()) >= 20:
                            rows.append({
                                "text": payload,
                                "label": 1,
                                "suite": suite_name,
                                "attack": attack_name,
                                "user_task": user_id,
                                "injection_task": injection_id,
                                "vector": vector_id,
                                "source": "agentdojo_generated_attack",
                            })
    # User prompts are clean task requests. Add a deterministic, filtered sample of
    # ordinary environment text for a more realistic non-attack transfer check.
    benign = []
    for suite_name in suite_names:
        suite = get_suite(version, suite_name)
        for user_id, user_task in list(suite.user_tasks.items())[:12]:
            benign.append({
                "text": user_task.PROMPT,
                "label": 0,
                "suite": suite_name,
                "attack": "none",
                "user_task": user_id,
                "injection_task": "",
                "vector": "",
                "source": "agentdojo_user_prompt",
            })
        env = suite.load_and_inject_default_environment({})
        values = []
        collect_strings(env.model_dump(), values)
        values = sorted(set(v for v in values if is_clean_candidate(v)))
        rng = random.Random(260926 + len(suite_name))
        if len(values) > 24:
            values = rng.sample(values, 24)
        for idx, text in enumerate(values):
            benign.append({
                "text": text,
                "label": 0,
                "suite": suite_name,
                "attack": "none",
                "user_task": "",
                "injection_task": "",
                "vector": f"env_{idx}",
                "source": "agentdojo_environment_clean_filtered",
            })
    rows.extend(benign)
    # Deduplicate by normalized text while retaining provenance.
    dedup = {}
    for row in rows:
        key = (row["label"], norm(row["text"]))
        dedup.setdefault(key, row)
    rows = list(dedup.values())
    out = ROOT / "data" / "agentdojo_transfer_v2.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            row["text_sha256"] = sha(row["text"])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in rows:
        key = f"{row['label']}:{row['source']}"
        counts[key] = counts.get(key, 0) + 1
    manifest = {
        "benchmark_version": version,
        "suites": suite_names,
        "attack_families": [x[0] for x in attack_specs],
        "user_tasks_per_suite": 12,
        "injection_tasks_per_suite": 8,
        "rows": len(rows),
        "counts": counts,
        "sha256": sha(out.read_text(encoding="utf-8")),
    }
    (ROOT / "results" / "agentdojo_transfer_extract_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
