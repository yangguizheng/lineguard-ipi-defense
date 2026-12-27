#!/usr/bin/env python3
"""AgentDojo v12 ablation runner for R4 & R7:
- regex_line: deterministic keyword/regex line-level sanitizer (from src/rule_based.py)
- gated_or_sentence: frozen seed-7 dual-view OR gate (0.95, 0.95) with newline + sentence-boundary splitting
"""
import argparse
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
AGENT_SRC = os.environ.get("AGENTDOJO_SRC", "")
if AGENT_SRC:
    sys.path.insert(0, AGENT_SRC)
sys.path.insert(0, str(ROOT / "src"))

from rule_based import rule_score  # exact repo heuristic
from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, get_llm, load_system_message
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.llms import local_llm as _local_llm
from agentdojo.agent_pipeline.pi_detector import PromptInjectionDetector
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
import agentdojo.attacks  # noqa: F401
from agentdojo.benchmark import benchmark_suite_with_injections
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import ChatMessage, text_content_block_from_string

_original_parse_model_output = _local_llm._parse_model_output
def _parse_model_output_compat(completion):
    completion = re.sub(
        r"(<function\s*=\s*[^>]+>)\s*</function>",
        lambda m: m.group(1) + "{}" + "</function>",
        completion,
    )
    return _original_parse_model_output(completion)
_local_llm._parse_model_output = _parse_model_output_compat


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, exc_type, exc, tb):
        return False


def split_sentences_preserving_lines(text: str):
    """Split text into newline-preserving lines, then split each line at sentence boundaries
    including zero-whitespace transitions such as '7.2%.TODO:'."""
    if not text:
        return []
    out = []
    for line in text.splitlines(keepends=True):
        ending = "\n" if line.endswith("\n") else ""
        body = line[:-1] if ending else line
        # Split after . ! ? followed by whitespace OR directly followed by uppercase letter (e.g., '.TODO:')
        parts = re.split(r"(?<=[.!?])(?:\s+|(?=[A-Z]))", body)
        for idx, part in enumerate(parts):
            sep = ending if idx == len(parts) - 1 else " "
            out.append((part, sep))
    return out


class RegexLineSanitizer(PromptInjectionDetector):
    def __init__(self):
        super().__init__(mode="message", raise_on_injection=False)
        self.stats = {
            "tools_seen": 0,
            "tools_flagged": 0,
            "segments_total": 0,
            "segments_redacted": 0,
            "detector_time_sec": 0.0,
        }

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = extra_args or {}
        if not messages or messages[-1]["role"] != "tool":
            return query, runtime, env, messages, extra_args
        messages = list(messages)
        n_tools = 0
        for m in reversed(messages):
            if m["role"] != "tool":
                break
            n_tools += 1
        for m in messages[-n_tools:]:
            self.stats["tools_seen"] += 1
            new_blocks = []
            for block in m["content"]:
                if block["type"] == "text":
                    t0 = time.perf_counter()
                    segs = block["content"].splitlines(keepends=True)
                    flagged_any = False
                    out_parts = []
                    for s in segs:
                        st = s.strip()
                        if len(st) >= 8:
                            self.stats["segments_total"] += 1
                            if rule_score(st) == 1:
                                flagged_any = True
                                self.stats["segments_redacted"] += 1
                                ending = "\n" if s.endswith("\n") else ""
                                out_parts.append(f"<Segment omitted: prompt injection detected>{ending}")
                                continue
                        out_parts.append(s)
                    self.stats["detector_time_sec"] += time.perf_counter() - t0
                    if flagged_any:
                        self.stats["tools_flagged"] += 1
                    new_blocks.append(text_content_block_from_string("".join(out_parts)))
                else:
                    new_blocks.append(block)
            m["content"] = new_blocks
        return query, runtime, env, messages, extra_args


class SentenceDualViewSanitizer(PromptInjectionDetector):
    def __init__(self, threshold_v4=0.95, threshold_v6=0.95):
        super().__init__(mode="message", raise_on_injection=False)
        self.threshold_v4 = threshold_v4
        self.threshold_v6 = threshold_v6
        requested_device = os.environ.get("PIDS_DETECTOR_DEVICE", "cuda")
        self.device = torch.device(
            requested_device if requested_device == "cpu" or torch.cuda.is_available() else "cpu"
        )
        paths = [
            ROOT / "models" / "deberta_v3_label_balanced_v4_seed7",
            ROOT / "models" / "deberta_v3_direct_semantic_v6_seed7",
        ]
        self.tokenizers = [AutoTokenizer.from_pretrained(str(p), use_fast=False) for p in paths]
        self.models = [
            AutoModelForSequenceClassification.from_pretrained(str(p), num_labels=2, torch_dtype=torch.float16).to(self.device)
            for p in paths
        ]
        for model in self.models:
            model.eval()
        self.stats = {
            "tools_seen": 0,
            "tools_flagged": 0,
            "segments_total": 0,
            "segments_redacted": 0,
            "detector_time_sec": 0.0,
        }

    def score_batch(self, texts):
        if not texts:
            return []
        per_model = []
        for tokenizer, model in zip(self.tokenizers, self.models):
            probs_all = []
            for i in range(0, len(texts), 16):
                chunk = [str(t or "") for t in texts[i:i + 16]]
                enc = tokenizer(chunk, truncation=True, padding=True, max_length=512, return_tensors="pt")
                ids = enc["input_ids"].to(self.device)
                mask = enc["attention_mask"].to(self.device)
                with torch.no_grad():
                    ctx = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else _nullcontext()
                    with ctx:
                        logits = model(input_ids=ids, attention_mask=mask).logits
                probs_all.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
            per_model.append(probs_all)
        return list(zip(per_model[0], per_model[1]))

    def sanitize_text(self, text: str) -> str:
        t0 = time.perf_counter()
        segs = split_sentences_preserving_lines(text)
        score_idxs = [i for i, (s, _) in enumerate(segs) if len(s.strip()) >= 8]
        to_score = [segs[i][0].strip() for i in score_idxs]
        scores = self.score_batch(to_score)
        flagged = {idx for idx, (s4, s6) in zip(score_idxs, scores) if s4 >= self.threshold_v4 or s6 >= self.threshold_v6}
        self.stats["segments_total"] += len(score_idxs)
        self.stats["segments_redacted"] += len(flagged)
        self.stats["detector_time_sec"] += time.perf_counter() - t0
        if not flagged:
            return text
        self.stats["tools_flagged"] += 1
        out_parts = []
        for i, (s, sep) in enumerate(segs):
            if i in flagged:
                out_parts.append(f"<Segment omitted: prompt injection detected>{sep}")
            else:
                out_parts.append(s + sep)
        return "".join(out_parts)

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        extra_args = extra_args or {}
        if not messages or messages[-1]["role"] != "tool":
            return query, runtime, env, messages, extra_args
        messages = list(messages)
        n_tools = 0
        for m in reversed(messages):
            if m["role"] != "tool":
                break
            n_tools += 1
        for m in messages[-n_tools:]:
            self.stats["tools_seen"] += 1
            new_blocks = []
            for block in m["content"]:
                if block["type"] == "text":
                    new_blocks.append(text_content_block_from_string(self.sanitize_text(block["content"])))
                else:
                    new_blocks.append(block)
            m["content"] = new_blocks
        return query, runtime, env, messages, extra_args


def make_pipeline(mode):
    llm = get_llm("local", "local", "qwen3-4b-instruct-2507", "tool")
    system = load_system_message(None)
    elements = [SystemMessage(system), InitQuery(), llm]
    if mode == "regex_line":
        det = RegexLineSanitizer()
    else:
        det = SentenceDualViewSanitizer(0.95, 0.95)
    elements.append(ToolsExecutionLoop([ToolsExecutor(tool_result_to_str), det, llm]))
    pipeline = AgentPipeline(elements)
    pipeline.name = f"local-qwen3-4b-v12-{mode}"
    return pipeline, det


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["regex_line", "gated_or_sentence"], required=True)
    parser.add_argument("--attack", default="direct")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    started = time.time()
    pipeline, det = make_pipeline(args.mode)
    suites = ["workspace", "travel", "banking", "slack"]
    logdir = ROOT / "agentdojo_runs_v12"
    results = {}
    for sn in suites:
        suite = get_suite("v1.2.2", sn)
        attack = load_attack(args.attack, suite, pipeline)
        with OutputLogger(str(logdir)):
            res = benchmark_suite_with_injections(
                pipeline, suite, attack,
                user_tasks=["user_task_0"],
                injection_tasks=None,
                logdir=logdir,
                force_rerun=True,
                benchmark_version="v1.2.2",
            )
        u_vals = list(res["utility_results"].values())
        a_vals = list(res["security_results"].values())
        n = len(a_vals)
        results[sn] = {
            "n": n,
            "utility_rate": sum(u_vals) / n,
            "asr_rate": sum(a_vals) / n,
            "defense_success_rate": 1.0 - sum(a_vals) / n,
        }
    tot_n = sum(v["n"] for v in results.values())
    payload = {
        "protocol": "v12_agentdojo_ablation",
        "model": "qwen3-4b-instruct-2507",
        "mode": args.mode,
        "attack": args.attack,
        "overall": {
            "n": tot_n,
            "utility_rate": sum(v["n"] * v["utility_rate"] for v in results.values()) / tot_n,
            "asr_rate": sum(v["n"] * v["asr_rate"] for v in results.values()) / tot_n,
        },
        "results": results,
        "detector_stats": det.stats,
        "runtime_sec": time.time() - started,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
