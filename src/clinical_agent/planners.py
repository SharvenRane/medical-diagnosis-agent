"""Planners: a local open weights LLM using its native tool calling, and a scripted workflow baseline."""
from __future__ import annotations

import json
import re
import time
from typing import Any

from .agent import PlannerStep, parse_tool_calls


class HFToolPlanner:
    """Greedy decoding with a Hugging Face chat model whose template supports ``tools=``."""

    def __init__(self, model_id: str, device: str = "cuda", dtype: str = "bfloat16", max_new_tokens: int = 256,
                 lenient_parse: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.lenient_parse = lenient_parse
        self.name = model_id.split("/")[-1] + ("" if lenient_parse else "-strict")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device).eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def next(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> PlannerStep:
        prompt = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        new = out[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        rest, calls = parse_tool_calls(text, lenient=self.lenient_parse)
        return PlannerStep(rest, calls, int(inputs["input_ids"].shape[1]), int(new.shape[0]), seconds)


CXR_ID = re.compile(r"MCUCXR_\d{4}")
CT_ID = re.compile(r"KiTS-\d{5}")


class ScriptedPlanner:
    """A hand written workflow: regular expressions pick the case ids and the intent, then fixed calls.

    It is the non agentic baseline a team would build first. It knows the question templates it was
    written for, so it is an upper bound on those and brittle on anything else.
    """

    name = "scripted-workflow"

    def next(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> PlannerStep:
        question = next(m["content"] for m in messages if m["role"] == "user")
        q = question.lower()
        done = [m for m in messages if m["role"] == "tool"]
        results = [json.loads(m["content"]) for m in done]
        cxr, ct = CXR_ID.findall(question), CT_ID.findall(question)
        wanted: list[tuple[str, str]] = []
        if any(w in q for w in ("blood pressure", "prescribe", "treatment", "medication", "liver", "lab ")):
            return PlannerStep("ANSWER: CANNOT ANSWER, the tools do not provide that.", [])
        for cid in cxr:
            if "tuberculosis" in q or " tb" in q:
                wanted.append(("chest_xray_tb_classifier", cid))
            if "lung" in q:
                wanted.append(("chest_xray_lung_fields", cid))
            if any(w in q for w in ("age", "sex", "old", "male", "female")):
                wanted.append(("chest_xray_patient_demographics", cid))
        for cid in ct:
            if any(w in q for w in ("tumor", "kidney", "renal", "mass")):
                wanted.append(("ct_kidney_tumor_segmentation", cid))
            if any(w in q for w in ("age", "sex", "scanner", "manufacturer", "old")):
                wanted.append(("ct_study_info", cid))
        if len(done) < len(wanted):
            name, cid = wanted[len(done)]
            return PlannerStep("", [{"name": name, "arguments": {"case_id": cid}}])
        if any("error" in r for r in results) or not wanted:
            return PlannerStep("ANSWER: CANNOT ANSWER, " + (next((r["error"] for r in results if "error" in r), "no usable case id")), [])
        return PlannerStep("ANSWER: " + self.format_answer(q, results), [])

    @staticmethod
    def format_answer(q: str, results: list[dict[str, Any]]) -> str:
        """Fixed answer templates for the question shapes this workflow was written for."""
        tb = [r for r in results if "tb_probability" in r]
        seg = [r for r in results if "tumor_volume_ml" in r]
        parts = []
        if "highest" in q and len(tb) > 1:
            best = max(tb, key=lambda r: r["tb_probability"])
            return f"{best['case_id']} ({best['tb_probability']})"
        if "larger" in q and len(seg) > 1:
            a, b = sorted(seg, key=lambda r: -r["tumor_volume_ml"])[:2]
            return f"{a['case_id']}, larger by {round(a['tumor_volume_ml'] - b['tumor_volume_ml'], 1)} mL"
        for r in results:
            if "age_years" in r and "old" in q:
                parts.append(f"age {r['age_years']}")
            if "scanner_manufacturer" in r and ("scanner" in q or "manufacturer" in q):
                parts.append(f"scanner {r['scanner_manufacturer']}")
            if "tb_probability" in r:
                if "yes or no" in q:
                    parts.append("yes" if r["predicted_label"] == "tuberculosis" else "no")
                else:
                    parts.append(f"tuberculosis probability {r['tb_probability']}")
            if "left_to_right_ratio" in r:
                parts.append(f"left to right ratio {r['left_to_right_ratio']}")
            if "tumor_volume_ml" in r:
                if "yes or no" in q:
                    parts.append("yes" if r["tumor_found"] else "no")
                elif "kidney volume" in q:
                    parts.append(f"kidney volume {r['kidney_volume_ml']} mL")
                elif "extent" in q:
                    parts.append(f"largest tumor extent {r['largest_tumor_extent_mm']} mm")
                else:
                    parts.append(f"tumor volume {r['tumor_volume_ml']} mL")
        return ", ".join(parts)
