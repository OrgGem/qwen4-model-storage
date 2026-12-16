"""
Jev-style single-pass Decision Client for local llama-server (Qwen4-35B-A3B).
Supports text + images (multimodal) with 3 Jev modes:
  - decide_boolean (Yes/No probability)
  - decide_choice  (Multi-option probability distribution)
  - decide_rating  (1..9 ordered scale + expected score)

Zero external dependencies (Python 3 stdlib only).
"""

import base64
import json
import math
import mimetypes
import os
import time
import urllib.request
from typing import Dict, List, Optional, Sequence


def _encode_image(image_path_or_url: str) -> str:
    if image_path_or_url.startswith(("http://", "https://", "data:")):
        return image_path_or_url
    mime, _ = mimetypes.guess_type(image_path_or_url)
    if not mime:
        mime = "image/png"
    with open(image_path_or_url, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _build_content(prompt_text: str, images: Optional[Sequence[str]] = None):
    if not images:
        return prompt_text
    parts = [{"type": "image_url", "image_url": {"url": _encode_image(img)}} for img in images]
    parts.append({"type": "text", "text": prompt_text})
    return parts


def _softmax_from_logprobs(label_logprobs: Dict[str, float]) -> Dict[str, float]:
    if not label_logprobs:
        return {}
    m = max(label_logprobs.values())
    exps = {k: math.exp(v - m) for k, v in label_logprobs.items()}
    total = sum(exps.values())
    return {k: (v / total if total > 0 else 0.0) for k, v in exps.items()}


class JevClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: int = 120):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _query_single_token(
        self,
        prompt_text: str,
        labels: Sequence[str],
        images: Optional[Sequence[str]] = None,
        system_prompt: Optional[str] = None,
    ) -> dict:
        # GBNF grammar constrains output strictly to one of the single-token labels.
        grammar = "root ::= " + " | ".join(f'"{lbl}"' for lbl in labels)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": _build_content(prompt_text, images)})

        payload = {
            "model": "qwen4",
            "messages": messages,
            "max_tokens": 1,
            "temperature": 1.0,  # Keep raw calibrated logits for probability calculation
            "top_p": 1.0,
            "min_p": 0.0,
            "logprobs": True,
            "top_logprobs": max(len(labels) + 4, 10),
            "grammar": grammar,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )

        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = res["choices"][0]
        chosen_token = (choice["message"].get("content") or "").strip()

        # Extract logprobs for each allowed label
        raw_lp: Dict[str, float] = {}
        lp_info = choice.get("logprobs") or {}
        content_lps = lp_info.get("content") or []
        if content_lps:
            first_tok = content_lps[0]
            candidates = first_tok.get("top_logprobs") or []
            for item in candidates:
                tok = item.get("token", "").strip()
                if tok in labels and tok not in raw_lp:
                    raw_lp[tok] = float(item["logprob"])
            # Fallback: include the selected token itself if not listed
            sel = first_tok.get("token", "").strip()
            if sel in labels and sel not in raw_lp:
                raw_lp[sel] = float(first_tok.get("logprob", 0.0))

        # Assign floor logprob to any allowed label that didn't appear in top_logprobs
        floor_lp = min(raw_lp.values(), default=-20.0) - 10.0
        for lbl in labels:
            if lbl not in raw_lp:
                raw_lp[lbl] = floor_lp

        probs = _softmax_from_logprobs(raw_lp)
        best_label = max(probs, key=probs.get) if probs else chosen_token
        timings = res.get("timings") or {}

        return {
            "label": best_label,
            "sampled_token": chosen_token,
            "probs": probs,
            "latency_ms": round(latency_ms, 1),
            "prompt_tokens": timings.get("prompt_n"),
            "prefill_tps": round(timings.get("prompt_per_second", 0.0), 1),
        }

    def decide_boolean(
        self,
        state: str,
        question: str,
        images: Optional[Sequence[str]] = None,
    ) -> dict:
        """Jev Noul mode: binary True/False judgment with calibrated probability."""
        prompt = (
            f"DATA:\n{state}\n\n"
            f"QUESTION: {question}\n"
            "Answer with a single character ONLY: Y (Yes/True) or N (No/False)."
        )
        r = self._query_single_token(
            prompt,
            labels=["Y", "N"],
            images=images,
            system_prompt="You are a strict decision engine. Output only Y or N.",
        )
        p_true = r["probs"].get("Y", 0.0)
        p_false = r["probs"].get("N", 0.0)
        return {
            "decision": p_true >= p_false,
            "p_true": round(p_true, 4),
            "p_false": round(p_false, 4),
            "latency_ms": r["latency_ms"],
            "prompt_tokens": r["prompt_tokens"],
            "prefill_tps": r["prefill_tps"],
        }

    def decide_choice(
        self,
        state: str,
        question: str,
        options: Sequence[str],
        images: Optional[Sequence[str]] = None,
    ) -> dict:
        """Jev Choice mode: select the best option with probability distribution."""
        if not (2 <= len(options) <= 26):
            raise ValueError("options must contain between 2 and 26 items")
        letters = [chr(ord("A") + i) for i in range(len(options))]
        opt_lines = "\n".join(f"{let}. {opt}" for let, opt in zip(letters, options))
        prompt = (
            f"DATA:\n{state}\n\n"
            f"QUESTION: {question}\n"
            f"OPTIONS:\n{opt_lines}\n\n"
            f"Answer with a single option letter ONLY ({', '.join(letters)})."
        )
        r = self._query_single_token(
            prompt,
            labels=letters,
            images=images,
            system_prompt="You are a strict classification engine. Output only the single option letter.",
        )
        best_idx = letters.index(r["label"])
        prob_by_opt = {opt: round(r["probs"][let], 4) for let, opt in zip(letters, options)}
        return {
            "choice": options[best_idx],
            "index": best_idx,
            "label": r["label"],
            "probabilities": prob_by_opt,
            "latency_ms": r["latency_ms"],
            "prompt_tokens": r["prompt_tokens"],
            "prefill_tps": r["prefill_tps"],
        }

    def decide_rating(
        self,
        state: str,
        question: str,
        min_val: int = 1,
        max_val: int = 5,
        rubric: Optional[str] = None,
        images: Optional[Sequence[str]] = None,
    ) -> dict:
        """Jev Rating mode: score on a 1..9 ordered scale with expected value."""
        if not (0 <= min_val < max_val <= 9):
            raise ValueError("Rating scale must be single digits within 0..9")
        digits = [str(i) for i in range(min_val, max_val + 1)]
        rubric_block = f"\nRUBRIC:\n{rubric}\n" if rubric else ""
        prompt = (
            f"DATA:\n{state}\n\n"
            f"TASK: {question}{rubric_block}\n"
            f"Output a single digit ONLY from {min_val} to {max_val}."
        )
        r = self._query_single_token(
            prompt,
            labels=digits,
            images=images,
            system_prompt="You are a strict scoring engine. Output only a single digit.",
        )
        expected = sum(int(d) * r["probs"][d] for d in digits)
        prob_by_score = {int(d): round(r["probs"][d], 4) for d in digits}
        return {
            "rating": int(r["label"]),
            "expected_score": round(expected, 3),
            "probabilities": prob_by_score,
            "latency_ms": r["latency_ms"],
            "prompt_tokens": r["prompt_tokens"],
            "prefill_tps": r["prefill_tps"],
        }


if __name__ == "__main__":
    client = JevClient()

    print("=== 1. Boolean (Noul) ===")
    res1 = client.decide_boolean(
        state="Khách hàng nhắn: 'Đơn hàng #9821 bị giao thiếu 2 sản phẩm và hộp bị móp nặng, tôi muốn hoàn tiền ngay!'",
        question="Khách hàng này có đang yêu cầu hoàn tiền (refund) không?",
    )
    print(json.dumps(res1, ensure_ascii=False, indent=2))

    print("\n=== 2. Choice ===")
    res2 = client.decide_choice(
        state="Server log: ERROR 502 Bad Gateway upstream prematurely closed connection while reading response header from nginx",
        question="Phân loại sự cố này thuộc nhóm nào?",
        options=["Lỗi mạng / Proxy", "Lỗi ổ cứng hết dung lượng", "Lỗi xác thực mật khẩu", "Yêu cầu nâng cấp tính năng"],
    )
    print(json.dumps(res2, ensure_ascii=False, indent=2))

    print("\n=== 3. Rating (1-5) ===")
    res3 = client.decide_rating(
        state="Sản phẩm dùng khá ổn, đóng gói cẩn thận nhưng giao hàng hơi chậm 2 ngày so với dự kiến.",
        question="Đánh giá mức độ hài lòng của khách hàng (1 = rất tệ, 5 = rất hài lòng).",
        min_val=1,
        max_val=5,
    )
    print(json.dumps(res3, ensure_ascii=False, indent=2))
