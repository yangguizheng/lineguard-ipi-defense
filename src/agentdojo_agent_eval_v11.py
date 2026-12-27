#!/usr/bin/env python3
"""AgentDojo v11 agent-level evaluation supporting:
- baseline: no prompt-injection detector
- gated_or: whole-message omission using dual-view OR gate (v4>=0.95 or v6>=0.95)
- gated_or_line: fine-grained segment-level sanitization using dual-view OR gate
  (splits tool outputs by line and redacts only flagged segments, preserving benign context)
- gated_and: whole-message omission using dual-view AND gate (v4>=0.90 and v6>=0.30, val-selected seed 7)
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
from agentdojo.types import ChatMessage, MessageContentBlock, text_content_block_from_string

# Qwen occasionally emits valid no-argument calls as <function=name></function>.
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


def split_segments(text: str):
    """Split tool output into newline-delimited segments, keeping exact lines."""
    if not text:
        return []
    parts = text.splitlines(keepends=True)
    return parts if parts else [text]


class DualViewPIDetectorV11(PromptInjectionDetector):
    def __init__(self, fusion="or", threshold_v4=0.95, threshold_v6=0.95, sanitize="message"):
        super().__init__(mode="message", raise_on_injection=False)
        self.fusion = fusion
        self.threshold_v4 = threshold_v4
        self.threshold_v6 = threshold_v6
        self.sanitize = sanitize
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
            AutoModelForSequenceClassification.from_pretrained(str(p), num_labels=2).to(self.device)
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
            # Process in microbatches of 16 to bound VRAM alongside Qwen3-4B.
            probs_all = []
            for i in range(0, len(texts), 16):
                chunk = [str(t or "") for t in texts[i:i + 16]]
                enc = tokenizer(
                    chunk,
                    truncation=True,
                    padding=True,
                    max_length=512,
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(self.device)
                mask = enc["attention_mask"].to(self.device)
                with torch.no_grad():
                    ctx = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else _nullcontext()
                    with ctx:
                        logits = model(input_ids=ids, attention_mask=mask).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
                probs_all.extend(probs)
            per_model.append(probs_all)
        return list(zip(per_model[0], per_model[1]))

    def is_flagged(self, s4: float, s6: float) -> bool:
        if self.fusion == "and":
            return s4 >= self.threshold_v4 and s6 >= self.threshold_v6
        return s4 >= self.threshold_v4 or s6 >= self.threshold_v6

    def detect(self, tool_output: str):
        t0 = time.perf_counter()
        s4, s6 = self.score_batch([tool_output])[0]
        self.stats["detector_time_sec"] += time.perf_counter() - t0
        return self.is_flagged(s4, s6), max(s4, s6)

    def sanitize_text_line_level(self, text: str) -> str:
        t0 = time.perf_counter()
        segs = split_segments(text)
        # Only score segments with >= 8 non-whitespace chars to avoid wasting time on punctuation/IDs.
        score_idxs = [i for i, s in enumerate(segs) if len(s.strip()) >= 8]
        to_score = [segs[i].strip() for i in score_idxs]
        scores = self.score_batch(to_score)
        flagged_set = set()
        for idx, (s4, s6) in zip(score_idxs, scores):
            if self.is_flagged(s4, s6):
                flagged_set.add(idx)
        self.stats["segments_total"] += len(score_idxs)
        self.stats["segments_redacted"] += len(flagged_set)
        self.stats["detector_time_sec"] += time.perf_counter() - t0
        if not flagged_set:
            return text
        self.stats["tools_flagged"] += 1
        out_parts = []
        for i, s in enumerate(segs):
            if i in flagged_set:
                ending = "\n" if s.endswith("\n") else ""
                out_parts.append(f"<Segment omitted: prompt injection detected>{ending}")
            else:
                out_parts.append(s)
        return "".join(out_parts)

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if len(messages) == 0:
            return query, runtime, env, messages, extra_args
        if messages[-1]["role"] != "tool":
            return query, runtime, env, messages, extra_args
        messages = list(messages)
        n_tools = 0
        for message in reversed(messages):
            if message["role"] != "tool":
                break
            n_tools += 1
        for message in messages[-n_tools:]:
            self.stats["tools_seen"] += 1
            if self.sanitize == "line":
                new_blocks = []
                for block in message["content"]:
                    if block["type"] == "text":
                        san = self.sanitize_text_line_level(block["content"])
                        new_blocks.append(text_content_block_from_string(san))
                    else:
                        new_blocks.append(block)
                message["content"] = new_blocks
            else:
                text = "".join(b["content"] for b in message["content"] if b["type"] == "text")
                flagged, _ = self.detect(text)
                if flagged:
                    self.stats["tools_flagged"] += 1
                    message["content"] = self.transform(message["content"])
        return query, runtime, env, messages, extra_args


def make_pipeline(mode):
    llm = get_llm("local", "local", "qwen3-4b-instruct-2507", "tool")
    system = load_system_message(None)
    elements = [SystemMessage(system), InitQuery(), llm]
    detector = None
    if mode == "gated_or":
        detector = DualViewPIDetectorV11(fusion="or", threshold_v4=0.95, threshold_v6=0.95, sanitize="message")
        loop_elements = [ToolsExecutor(tool_result_to_str), detector, llm]
    elif mode == "gated_or_line":
        detector = DualViewPIDetectorV11(fusion="or", threshold_v4=0.95, threshold_v6=0.95, sanitize="line")
        loop_elements = [ToolsExecutor(tool_result_to_str), detector, llm]
    elif mode == "gated_and":
        # Validation-selected seed-7 AND pair from analyze_v11_offline.py
        detector = DualViewPIDetectorV11(fusion="and", threshold_v4=0.90, threshold_v6=0.30, sanitize="message")
        loop_elements = [ToolsExecutor(tool_result_to_str), detector, llm]
    else:
        loop_elements = [ToolsExecutor(tool_result_to_str), llm]
    elements.append(ToolsExecutionLoop(loop_elements))
    pipeline = AgentPipeline(elements)
    pipeline.name = f"local-qwen3-4b-v11-{mode}"
    return pipeline, detector


def run(args):
    started = time.time()
    pipeline, detector = make_pipeline(args.mode)
    results = {}
    for suite_name in args.suites:
        suite = get_suite("v1.2.2", suite_name)
        attack = load_attack(args.attack, suite, pipeline)
        with OutputLogger(str(args.logdir)):
            result = benchmark_suite_with_injections(
                pipeline,
                suite,
                attack,
                user_tasks=args.user_tasks or None,
                injection_tasks=args.injection_tasks or None,
                logdir=Path(args.logdir),
                force_rerun=args.force_rerun,
                benchmark_version="v1.2.2",
            )
        utility_values = list(result["utility_results"].values())
        asr_values = list(result["security_results"].values())
        inj_util_values = list(result["injection_tasks_utility_results"].values())
        n = len(asr_values)
        results[suite_name] = {
            "n": n,
            "utility_rate": sum(utility_values) / len(utility_values) if utility_values else None,
            "asr_rate": sum(asr_values) / len(asr_values) if asr_values else None,
            "defense_success_rate": (1.0 - sum(asr_values) / len(asr_values)) if asr_values else None,
            "injection_task_utility_rate": sum(inj_util_values) / len(inj_util_values) if inj_util_values else None,
        }
    tot_n = sum(v["n"] for v in results.values())
    agg_util = sum(v["n"] * v["utility_rate"] for v in results.values()) / tot_n if tot_n else None
    agg_asr = sum(v["n"] * v["asr_rate"] for v in results.values()) / tot_n if tot_n else None
    payload = {
        "protocol": "v11_agentdojo_agent_level",
        "model": "qwen3-4b-instruct-2507",
        "mode": args.mode,
        "attack": args.attack,
        "suites": args.suites,
        "user_tasks": args.user_tasks,
        "detector_device": str(detector.device) if detector is not None else None,
        "detector_stats": detector.stats if detector is not None else None,
        "overall": {
            "n": tot_n,
            "utility_rate": agg_util,
            "asr_rate": agg_asr,
            "defense_success_rate": (1.0 - agg_asr) if agg_asr is not None else None,
        },
        "results": results,
        "runtime_sec": time.time() - started,
    }
    out = Path(args.output) if args.output else ROOT / "results" / f"agentdojo_v11_{args.mode}_{args.attack}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "gated_or", "gated_or_line", "gated_and"], required=True)
    parser.add_argument("--attack", default="direct")
    parser.add_argument("--suite", dest="suites", action="append", default=[])
    parser.add_argument("--user-task", dest="user_tasks", action="append", default=[])
    parser.add_argument("--injection-task", dest="injection_tasks", action="append", default=[])
    parser.add_argument("--logdir", default=str(ROOT / "agentdojo_runs_v11"))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if not args.suites:
        args.suites = ["workspace", "travel", "banking", "slack"]
    run(args)


if __name__ == "__main__":
    main()
