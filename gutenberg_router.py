import inspect
import os
import re
import sys
import torch
import gutenberg_chaotic_primordial_v0_3_3 as gcp

UNIFIED_CKPT = "Models/Gutenberg_Phase1_Unified.pt"
BASE_CKPT_384 = "Models/Test48.pt"
BASE_CKPT_512 = "Models/Logic_Stage4_100pct.pt"
MATH_PREFIX = "Math: "
EXPERTS = {
    "base": None,
    "common": "Adapters/Expert_Common_FullLoRA.pt",
    "logic": "Adapters/Expert_Logic_FullLoRA.pt",
    "track": "Adapters/Expert_Tracking_FullLoRA.pt",
    "chat": "Adapters/Expert_Chat_FullLoRA.pt",
}


class GutenbergModularRouter:
    def __init__(self, unified_ckpt=UNIFIED_CKPT, base_ckpt=BASE_CKPT_384, base_ckpt_512=BASE_CKPT_512):
        self.wrap_fn = next(
            fn for name, fn in inspect.getmembers(gcp, inspect.isfunction)
            if "lora" in name and any(w in name for w in ("apply", "inject", "wrap", "attach", "enable"))
        )
        self.engines = {}
        self.adapter_states = {}
        self.expert_dims = {"base": "384"}

        if unified_ckpt and os.path.exists(unified_ckpt):
            up = torch.load(unified_ckpt, map_location="cpu", weights_only=False)
            for dim_key, bdata in up["bases"].items():
                self.engines[dim_key] = self._build_engine_from_payload(
                    bdata, lora_alpha=bdata.get("lora_alpha", 64.0 if dim_key == "512" else 32.0)
                )
            self.adapter_states = up["adapters"]
            self.expert_dims = dict(up["expert_dims"])
        else:
            p384 = torch.load(base_ckpt, map_location="cpu", weights_only=False)
            p512 = torch.load(base_ckpt_512, map_location="cpu", weights_only=False)
            self.engines["384"] = self._build_engine_from_payload(p384, lora_alpha=32.0)
            self.engines["512"] = self._build_engine_from_payload(p512, lora_alpha=64.0)
            for name, path in EXPERTS.items():
                if path and os.path.exists(path):
                    ap = torch.load(path, map_location="cpu", weights_only=False)
                    sd = ap.get("lora_state_dict") or ap.get("adapter_state_dict") or ap.get("model_state_dict")
                    self.adapter_states[name] = sd
                    sample_k = next((k for k in sd if "delta_projection.lora_A" in k), next(iter(sd), ""))
                    in_dim = sd[sample_k].shape[-1] if sample_k in sd else 384
                    self.expert_dims[name] = "512" if in_dim == 512 else "384"

        self.active_expert = None
        self.active_engine = self.engines["384"]
        self.activate("base")

    def _build_engine_from_payload(self, base_payload, lora_alpha=32.0):
        tok_data = base_payload.get("tokenizer") or base_payload.get("tokenizer_state")
        tokenizer = gcp.BPETokenizer.from_dict(tok_data) if hasattr(gcp, "BPETokenizer") else None
        if tokenizer is None:
            for name, fn in inspect.getmembers(gcp, inspect.isfunction):
                if "from_dict" in name or "deserialize_tokenizer" in name:
                    tokenizer = fn(tok_data)
                    break

        cfg_dict = base_payload["model_config"]
        config = gcp.ModelConfig(
            **{k: v for k, v in cfg_dict.items() if k in inspect.signature(gcp.ModelConfig).parameters}
        )
        model = gcp.GutenbergChaoticPrimordial(config, tokenizer=tokenizer)
        model.load_state_dict(base_payload["model_state_dict"], strict=True)

        wsig = inspect.signature(self.wrap_fn)
        self.wrap_fn(
            model,
            **{
                k: v for k, v in [
                    ("rank", 32), ("lora_rank", 32),
                    ("alpha", lora_alpha), ("lora_alpha", lora_alpha),
                    ("dropout", 0.0), ("lora_dropout", 0.0),
                    ("target_modules", "all"), ("targets", "all"), ("lora_targets", "all"),
                ]
                if k in wsig.parameters
            },
        )
        base_gates = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if "memory_gate" in k
        }
        model.eval()
        return {
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
            "eos_id": getattr(tokenizer, "eos_id", getattr(tokenizer, "eos_token_id", 2)),
            "max_seq": getattr(config, "max_seq_len", 128),
            "base_gates": base_gates,
        }

    def activate(self, expert_name):
        adapter_key = "base" if expert_name in ("base", "math", "story") else expert_name
        if adapter_key == self.active_expert:
            return
        dim = self.expert_dims.get(adapter_key, "384")
        eng = self.engines[dim]
        model = eng["model"]
        with torch.no_grad():
            for pname, param in model.named_parameters():
                if "lora" in pname.lower():
                    param.zero_()
            if eng["base_gates"]:
                model.load_state_dict(eng["base_gates"], strict=False)
        if adapter_key != "base":
            sd = self.adapter_states.get(adapter_key)
            if sd is None:
                raise FileNotFoundError(f"Adapter for '{adapter_key}' not found.")
            model.load_state_dict(sd, strict=False)
        self.active_engine = eng
        self.active_expert = adapter_key

    def _generate(self, prompt, max_new_tokens=32, stop_markers=("\n",), temperature=0.0, top_k=12, rep_penalty=1.12):
        eng = self.active_engine
        model = eng["model"]
        tokenizer = eng["tokenizer"]
        eos_id = eng["eos_id"]
        max_seq = eng["max_seq"]

        ids = [t for t in tokenizer.encode(prompt) if t != eos_id]
        prompt_len = len(ids)
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-max_seq:]], dtype=torch.long)
            with torch.no_grad():
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
            next_logits = logits[0, -1, :].clone()
            if rep_penalty > 1.0:
                for prev_id in set(ids[prompt_len:]):
                    if next_logits[prev_id] > 0:
                        next_logits[prev_id] /= rep_penalty
                    else:
                        next_logits[prev_id] *= rep_penalty
            if temperature > 0.0:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                topk_probs, topk_idx = torch.topk(probs, k=min(top_k, probs.numel()))
                topk_probs = topk_probs / topk_probs.sum()
                next_id = int(topk_idx[torch.multinomial(topk_probs, 1)].item())
            else:
                next_id = int(torch.argmax(next_logits).item())
            if eos_id is not None and next_id == eos_id:
                break
            ids.append(next_id)
            tail = tokenizer.decode(ids)[len(prompt):]
            if any(m in tail for m in stop_markers):
                break
        out_text = tokenizer.decode(ids)[len(prompt):]
        for m in stop_markers:
            if m in out_text:
                out_text = out_text.split(m, 1)[0]
        return out_text.strip()

    def format_math_prompt(self, expr):
        s = expr.strip().rstrip("=").strip()
        if any(s.startswith(p) for p in ("Arith:", "Add:", "Sub:", "Mul:", "Div:", "PreAlg:", "Alg:", "Calc:", "Math:", "Solve:", "[MATH]")):
            return s
        m = re.match(r"^(\d+)\s*([\+\-\*\/])\s*(\d+)$", s)
        if m:
            a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
            if op == "+":
                return f"Add: {a} + {b} | A=({a//100},{(a//10)%10},{a%10}) B=({b//100},{(b//10)%10},{b%10}) ->"
            if op == "-":
                return f"Sub: {a} - {b} | A=({a//100},{(a//10)%10},{a%10}) B=({b//100},{(b//10)%10},{b%10}) ->"
            if op == "*":
                if a < 10 and b < 10:
                    return f"PreAlg: Eval 0 + {a} * {b} ->"
                if a < 10 and b >= 10:
                    a, b = b, a
                at, ao = divmod(a, 10)
                return f"Mul: {a} * {b} | A=({at},{ao})*{b} ->"
            if op == "/":
                return f"PreAlg: {a} / {b} ->"
        return f"Arith: {s} ->"

    def detect_route(self, text):
        t = text.strip()
        low = t.lower()
        for prefix, route in [
            ("/math ", "math"), ("/story ", "story"),
            ("/common ", "common"), ("/logic ", "logic"),
            ("/track ", "track"), ("/chat ", "chat"),
        ]:
            if low.startswith(prefix):
                return route, t[len(prefix):].strip()

        if t.startswith("[COMMON]") or low.startswith("fact:"):
            return "common", t
        if t.startswith("[TRACK]") or ("where is " in low and ("clue:" in low or "walked" in low or "moved" in low)):
            return "track", t
        if t.startswith("[LOGIC]") or low.startswith("clue:") or "taller than" in low or "older than" in low:
            return "logic", t
        if re.search(r"\d+\s*[\+\-\*\/]\s*\d+", t) or low.startswith(("solve:", "calc:", "math:", "[math]")):
            return "math", t
        if low.startswith("once upon a time"):
            return "story", t
        return "chat", t

    def run(self, user_input):
        route, clean_input = self.detect_route(user_input)
        self.activate(route)

        if route == "math":
            prompt = self.format_math_prompt(clean_input)
            ans = self._generate(prompt, max_new_tokens=64, stop_markers=("\n", "[MATH]"), temperature=0.0, rep_penalty=1.0)
            return route, ans

        if route == "story":
            ans = self._generate(clean_input, max_new_tokens=48, stop_markers=("\n\n",), temperature=0.0, rep_penalty=1.10)
            return route, ans

        if route == "common":
            prompt = clean_input if clean_input.startswith("[COMMON]") else f"[COMMON] {clean_input}"
            if not prompt.endswith("-> Ans:"):
                prompt = f"{prompt} -> Ans:"
            ans = self._generate(prompt, max_new_tokens=5, stop_markers=("\n", "->"), temperature=0.0, rep_penalty=1.0)
            return route, ans

        if route == "logic":
            prompt = clean_input if clean_input.startswith("[LOGIC]") else f"[LOGIC] {clean_input}"
            if not prompt.endswith("-> Ans:"):
                prompt = f"{prompt} -> Ans:"
            ans = self._generate(prompt, max_new_tokens=5, stop_markers=("\n", "->"), temperature=0.0, rep_penalty=1.0)
            return route, ans

        if route == "track":
            body = clean_input[len("[TRACK]"):].strip() if clean_input.startswith("[TRACK]") else clean_input
            if "Question:" in body:
                clue_part, q_part = body.split("Question:", 1)
                clue_part = clue_part.replace("Clue:", "").strip()
                q_part = q_part.replace("-> Ans:", "").strip()
            else:
                clue_part, q_part = body, "Where is it now?"
            p_state = f"[TRACK] Clue: {clue_part} -> State:"
            state = self._generate(p_state, max_new_tokens=24, stop_markers=("-> Question:", "->", "\n"), temperature=0.0, rep_penalty=1.0)
            state_map = {}
            for pair in state.split(","):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    k_clean, v_clean = k.strip(), v.strip()
                    if k_clean and v_clean:
                        state_map[k_clean.lower()] = (k_clean, v_clean)
            matched_key, ans = None, None
            best_pos = -1
            for k_low, (k_orig, v_orig) in state_map.items():
                m = re.search(rf"\b{re.escape(k_low)}\b", q_part, flags=re.IGNORECASE)
                if m and m.start() >= best_pos:
                    best_pos = m.start()
                    matched_key, ans = k_orig, v_orig
            if ans is None:
                p_ans = f"[TRACK] Clue: {clue_part} -> State: {state} -> Question: {q_part} -> Ans:"
                ans = self._generate(p_ans, max_new_tokens=6, stop_markers=("->", "\n"), temperature=0.0, rep_penalty=1.0)
                return route, f"{ans}  (scratchpad: {state} | fallback=neural)"
            return route, f"{ans}  (scratchpad: {state} | key: {matched_key}=)"

        prompt = clean_input if clean_input.startswith("[CHAT]") else f"[CHAT] User: {clean_input} -> Assistant:"
        ans = self._generate(
            prompt,
            max_new_tokens=40,
            stop_markers=("\n", "[CHAT]", "User:", "Assistant:", "->"),
            temperature=0.7,
            top_k=12,
            rep_penalty=1.18,
        )
        if len(ans) < 2:
            ans = self._generate(prompt, max_new_tokens=32, stop_markers=("\n", "[CHAT]", "User:", "Assistant:", "->"), temperature=0.0, rep_penalty=1.15)
        return route, ans


if __name__ == "__main__":
    router = GutenbergModularRouter()
    print(f"[UNIFIED ROUTER READY] Loaded {UNIFIED_CKPT} | experts={router.expert_dims}")
    checks = [
        ("MATH  ", "135 + 106 ="),
        ("STORY ", "Once upon a time"),
        ("COMMON", "[COMMON] Fact: Copper wire carries electric current well. Question: Does copper conduct electricity? -> Ans:"),
        ("LOGIC ", "[LOGIC] Clue: Tom is taller than Sam, and Sam is taller than Ben. Question: Is Tom taller than Ben? -> Ans:"),
        ("TRACK ", "[TRACK] Clue: The ball was inside the bedroom. Mia moved the ball to the office, and later Leo carried it to the barn. Question: Where is the ball located?"),
        ("CHAT  ", "How is your day going?"),
    ]
    for tag, q in checks:
        rt, out = router.run(q)
        print(f"  [{tag} -> {rt:<6}] {out}")
