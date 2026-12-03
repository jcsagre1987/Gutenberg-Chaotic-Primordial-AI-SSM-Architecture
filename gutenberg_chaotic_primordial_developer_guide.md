# Gutenberg Chaotic Primordial — Hands-On Developer Guide (`TEACHME.md`)

**Gutenberg Chaotic Primordial** is a CPU-first recurrent State Space Model (SSM) paired with **Delta-Rule Associative Memory** and hot-swappable **LoRA (Low-Rank Adaptation) experts**. Every model, adapter, and benchmark in this repository was designed, trained, and evaluated **100% on a consumer CPU** (AMD Ryzen 5 4600G, `threads=4`) without a discrete GPU.

This guide walks through how the architecture works, how to run the unified checkpoint, and how you can train base models, expand model dimensions, fine-tune new LoRA experts, and merge weights yourself.

---

## 1. Architecture & Phase 1 Capabilities

Each layer in `gutenberg_chaotic_primordial_v0_3_3.py` combines two complementary sequence mechanisms:
1. **Selective Recurrent SSM Block (`ssm_block`):** Linear-time token mixing (`delta_projection`, `input_projection`, `read_projection`) paired with a gated FFN (`gate_proj`, `up_proj`, `down_proj`).
2. **Delta-Rule Associative Memory (`memory` + `memory_ffn`):** Fast key-value state updates (`phrase_mix`, `context_mix`, `query_projection`, `key_projection`, `value_projection`, `beta_projection`, `gamma_projection`, `output_projection`) controlled by learnable **`memory_gate`** parameters.

### Phase 1 Verified Benchmark Baseline (`Gutenberg_Phase1_Unified.pt`)

| Route | Active Engine | Verified Score | Capability & Prompt Format |
| :--- | :--- | :---: | :--- |
| **`math`** | `384d / 5L` Base (`Test48`) | **100.0% (4/4)** | Multi-digit addition, subtraction with borrow, and multiplication with carry via digit-slot decomposition (`Add:`, `Sub:`, `Mul:`). |
| **`track`** | `512d / 6L` + `Track_S5` LoRA | **100.0% (32/32)** | Multi-entity state tracking (`[TRACK] Clue: ... -> State:`) paired with neuro-symbolic scratchpad lookup. |
| **`logic`** | `384d / 5L` `Expert_Logic` | **66.7% (2/3)** | Transitive comparisons and universal syllogisms (`[LOGIC] Clue: ... Question: ... -> Ans:`). |
| **`common`** | `384d / 5L` `Expert_Common` | **66.7% (2/3)** | Fact-grounded comprehension (`[COMMON] Fact: ... Question: ... -> Ans:`). |
| **`story`** | `384d / 5L` Base (`Test48`) | **Fluent** | Short-form narrative generation (`Once upon a time...`). |
| **`chat`** | `384d / 5L` `Expert_Chat` | **Coherent** | Conversational responses (`[CHAT] User: ... -> Assistant:`). |

---

## 2. Quickstart: Running the Unified Checkpoint

All Phase 1 base weights (`384d` and `512d`), tokenizers, `memory_gate` tensors, and LoRA adapters are bundled inside **`Models/Gutenberg_Phase1_Unified.pt`** (`223.1 MB`).

### Run Verification & Interactive CLI

```powershell
# Run the built-in 6-route diagnostic
python .\gutenberg_router.py

# Launch interactive mode in your terminal
python .\gutenberg_router.py --interactive
```

In interactive mode, routes are detected automatically or forced with slash prefixes (`/math`, `/track`, `/logic`, `/common`, `/story`, `/chat`):

```text
You > 135 + 106 =
[MATH] > Ones: 5+6=1(c1), Tens: 3+0+c1=4(c0), Hundreds: 1+1+c0=2 -> Sum: 241

You > [TRACK] Clue: The ball was inside the bedroom. Mia moved the ball to the office, and later Leo carried it to the barn. Question: Where is the ball located?
[TRACK] > barn  (scratchpad: ball=barn, Mia=office, Leo=barn | key: ball=)
```

### Use in Python

```python
import torch
from gutenberg_router import GutenbergModularRouter

torch.set_num_threads(4)  # Prevents OpenMP thread thrashing on 4–6 core CPUs
router = GutenbergModularRouter("Models/Gutenberg_Phase1_Unified.pt")

route, response = router.run("[LOGIC] Clue: Tom is taller than Sam, and Sam is taller than Ben. Question: Is Tom taller than Ben? -> Ans:")
print(f"[{route}] {response}")
```

---

## 3. How to Train & Expand a Base Model on CPU

### CPU Performance Rules
* **Pin thread count:** Always set `torch.set_num_threads(4)` on 6-core desktop CPUs. Using all logical threads increases cache contention on small batch sizes (`batch_size=1` to `8`).
* **Stay in FP32:** CPU AVX2/AVX-512 FP32 execution avoids BFloat16/FP16 emulation overhead and prevents numerical drift inside recurrent state scans.
* **Format-guided curricula:** Small SSMs learn algorithmic tasks dramatically faster when intermediate state slots are explicit in the training text (e.g., `Add: 135 + 106 | A=(1,3,5) B=(1,0,6) -> Ones: 5+6=1(c1)...`).

### Minimal Base Pretraining Template

```python
import json, torch
import torch.nn.functional as F
import gutenberg_chaotic_primordial_v0_3_3 as gcp

torch.set_num_threads(4)

# 1. Load an existing checkpoint (or initialize a fresh ModelConfig)
ckpt = torch.load("Models/Test48.pt", map_location="cpu", weights_only=False)
tok_data = ckpt.get("tokenizer") or ckpt.get("tokenizer_state")
tokenizer = gcp.BPETokenizer.from_dict(tok_data)

config = gcp.ModelConfig(**ckpt["model_config"])
model = gcp.GutenbergChaoticPrimordial(config, tokenizer=tokenizer)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.train()

# 2. Load JSONL training rows: {"text": "..."}
with open("train_data.jsonl", "r", encoding="utf-8") as f:
    samples = [json.loads(line)["text"] for line in f if line.strip()]

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
eos_id = getattr(tokenizer, "eos_id", 2)

for step in range(200):
    text = samples[step % len(samples)]
    ids = tokenizer.encode(text) + [eos_id]
    ids = ids[:config.max_seq_len]
    x = torch.tensor([ids[:-1]], dtype=torch.long)
    y = torch.tensor([ids[1:]], dtype=torch.long)

    optimizer.zero_grad()
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if (step + 1) % 25 == 0:
        print(f"step={step+1:03d} | loss={loss.item():.4f}")

# 3. Save standalone base checkpoint
torch.save({
    "model_config": ckpt["model_config"],
    "model_state_dict": model.state_dict(),
    "tokenizer": tok_data,
}, "Models/Custom_Base_Checkpoint.pt")
```

### Progressive Width & Depth Expansion (`384d/5L` -> `512d/6L`)
Rather than training a wider model from scratch on CPU, this repository uses **function-preserving tensor expansion**:
1. Copy the trained `384d` weights into the top-left `[:384, :384]` slice of a `512d` state dictionary.
2. Initialize the newly added `384:512` channels (and the 6th layer's residual output projections) with near-zero weights (`std=1e-3`) so the expanded model starts with the exact behavior of `Test48.pt` and gradually recruits the extra capacity during Stage 1–4 fine-tuning (`Models/Logic_Stage4_100pct.pt`).

---

## 4. How to Fine-Tune a Specialized LoRA Expert

Instead of modifying base weights for every new skill, freeze the backbone and inject **Rank-32 LoRA** adapters across all linear projections (`ssm_block` + `DeltaRuleAssociativeMemory`).

### Critical Rule: Snapshot `memory_gate`
In `GutenbergChaoticPrimordial`, each layer's `memory_gate` balances recurrent SSM state against associative memory. Always save `memory_gate` parameters inside your LoRA checkpoint alongside `lora_A` and `lora_B`, and restore `base_gates` before switching experts at inference time.

### Complete LoRA Fine-Tuning Script

```python
import inspect, json, torch
import torch.nn.functional as F
import gutenberg_chaotic_primordial_v0_3_3 as gcp

torch.set_num_threads(4)

BASE_CKPT = "Models/Logic_Stage4_100pct.pt"   # 512d backbone
OUT_ADAPTER = "Adapters/Custom_512d_LoRA.pt"
RANK, ALPHA = 32, 64.0

# 1. Load frozen base model
payload = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
tok_data = payload.get("tokenizer") or payload.get("tokenizer_state")
tokenizer = gcp.BPETokenizer.from_dict(tok_data)
config = gcp.ModelConfig(**payload["model_config"])
model = gcp.GutenbergChaoticPrimordial(config, tokenizer=tokenizer)
model.load_state_dict(payload["model_state_dict"], strict=True)

for p in model.parameters():
    p.requires_grad = False

# 2. Wrap all target modules with LoRA
wrap_fn = next(
    fn for name, fn in inspect.getmembers(gcp, inspect.isfunction)
    if "lora" in name and any(w in name for w in ("apply", "inject", "wrap", "attach", "enable"))
)
wsig = inspect.signature(wrap_fn)
wrap_fn(model, **{
    k: v for k, v in [
        ("rank", RANK), ("lora_rank", RANK),
        ("alpha", ALPHA), ("lora_alpha", ALPHA),
        ("dropout", 0.05), ("lora_dropout", 0.05),
        ("target_modules", "all"), ("targets", "all"), ("lora_targets", "all"),
    ] if k in wsig.parameters
})

# 3. Unfreeze LoRA weights + memory_gate
trainable = []
for name, param in model.named_parameters():
    if "lora_" in name or "memory_gate" in name:
        param.requires_grad = True
        trainable.append(param)

print(f"Trainable adapter parameters: {sum(p.numel() for p in trainable):,}")

# 4. Loss-masked fine-tuning (compute loss only after '-> Ans:')
with open("my_expert_train.jsonl", "r", encoding="utf-8") as f:
    rows = [json.loads(line)["text"] for line in f if line.strip()]

optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=0.01)
eos_id = getattr(tokenizer, "eos_id", 2)
model.train()

for step in range(300):
    row = rows[step % len(rows)]
    prompt_part, target_part = row.split("-> Ans:", 1)
    prompt_ids = tokenizer.encode(prompt_part + "-> Ans:")
    full_ids = (prompt_ids + tokenizer.encode(" " + target_part.strip()) + [eos_id])[:config.max_seq_len]

    x = torch.tensor([full_ids[:-1]], dtype=torch.long)
    y = torch.tensor([full_ids[1:]], dtype=torch.long)
    # Mask prompt tokens with -100 so the adapter focuses 100% on the answer span
    y[:, :max(0, len(prompt_ids) - 1)] = -100

    optimizer.zero_grad()
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer.step()

    if (step + 1) % 50 == 0:
        print(f"step={step+1:03d} | masked_loss={loss.item():.4f}")

# 5. Extract and save only LoRA + memory_gate tensors (~6–10 MB)
adapter_sd = {
    k: v.detach().cpu().clone()
    for k, v in model.state_dict().items()
    if "lora_" in k or "memory_gate" in k
}
torch.save({"lora_state_dict": adapter_sd, "rank": RANK, "alpha": ALPHA}, OUT_ADAPTER)
print(f"[SAVED] {OUT_ADAPTER}")
```

---

## 5. Neuro-Symbolic Scratchpad Lookup (Option A)

Small recurrent SSMs compress sequential context into a fixed-size state vector. When tracking 2–3 entities moving across rooms, asking the model to emit the final location in a single pass causes entity-swap errors.

To reach **100.0% (`32/32`)** on unseen tracking probes, `gutenberg_router.py` splits inference into two steps:
1. **Neural State Extraction:** The `512d` `Track_S5` LoRA reads the narrative and emits a structured key-value scratchpad:
   `[TRACK] Clue: ... -> State: ball=barn, Mia=office, Leo=barn`
2. **Deterministic Symbolic Lookup (with Neural Fallback):** Python parses `key=value` pairs from the scratchpad and matches the target entity in `Question:` via word-boundary regex (`\bkey\b`), falling back to neural generation (`-> Ans:`) only if no key matches.

---

## 6. Merging & Packaging Capabilities

Depending on how you want to distribute or deploy your experiment, use one of two merging workflows:

### Method 1: Modular Unified Bundle (Recommended for Multi-Skill Preservation)
`Models/Gutenberg_Phase1_Unified.pt` stores heterogeneous base models (`384d` + `512d`) and multiple LoRA experts inside one archive without altering any weights.

* **Pros:** Zero cross-task interference; supports mixed `384d` and `512d` experts simultaneously; preserves 100% of `math` and `track` accuracy.
* **How it works:** At runtime, `GutenbergModularRouter.activate(route)` zeros all `lora_*` tensors, resets `memory_gate` to the base snapshot, and loads the target expert's `lora_state_dict` in under a millisecond.

### Method 2: Dense LoRA Weight Folding (`W_merged = W + (alpha / r) * B @ A`)
If you want a **standalone, adapter-free `.pt` checkpoint** for a single `512d` skill (or a multi-task distilled LoRA), fold the LoRA matrices directly into the base linear weights:

```python
import torch

def fold_lora_into_base(base_ckpt_path, adapter_path, out_ckpt_path, rank=32, alpha=64.0):
    base = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    adapter = torch.load(adapter_path, map_location="cpu", weights_only=False)
    base_sd = base["model_state_dict"]
    lora_sd = adapter.get("lora_state_dict") or adapter.get("adapter_state_dict")

    scale = alpha / float(rank)
    merged_count = 0

    for key in list(lora_sd.keys()):
        if key.endswith(".lora_A"):
            prefix = key[:-len(".lora_A")]
            b_key = prefix + ".lora_B"
            # Locate corresponding base weight tensor
            for candidate in (prefix + ".weight", prefix + ".base_layer.weight"):
                if candidate in base_sd and b_key in lora_sd:
                    delta_w = (lora_sd[b_key] @ lora_sd[key]) * scale
                    base_sd[candidate] = base_sd[candidate] + delta_w.to(base_sd[candidate].dtype)
                    merged_count += 1
                    break
        elif "memory_gate" in key and key in base_sd:
            base_sd[key] = lora_sd[key].clone()

    torch.save({
        "model_config": base["model_config"],
        "model_state_dict": base_sd,
        "tokenizer": base.get("tokenizer") or base.get("tokenizer_state"),
    }, out_ckpt_path)
    print(f"[MERGED] Folded {merged_count} LoRA layers into {out_ckpt_path}")

# Example: bake Track_S5 permanently into a standalone 512d checkpoint
fold_lora_into_base(
    "Models/Logic_Stage4_100pct.pt",
    "Adapters/Track_S5_Polished_512d_LoRA.pt",
    "Models/Gutenberg_512d_TrackMerged.pt",
    rank=32,
    alpha=64.0,
)
```

> **Caution on Naive Multi-LoRA Addition:** Do not linearly add multiple specialized LoRAs (`W + ΔW_track + ΔW_logic + ΔW_chat`) into a single dense matrix without multi-task replay training. Overlapping updates to `DeltaRuleAssociativeMemory` projections (`key_projection`, `query_projection`) will degrade exact digit-slot math and state tracking.

---

## 7. Ideas for Your Own Experiments

If you forked or cloned this repository and want to push Phase 2 forward on CPU:
1. **Migrate `logic`, `common`, and `chat` to `512d`:** Retrain those three adapters on `Models/Logic_Stage4_100pct.pt` with balanced `Yes / No` counterfactual pairs to eliminate the `"Yes"` majority bias (`66.7%` -> `100%`) and retire the `384d` engine slot.
2. **Open-Vocabulary Entity Tracking:** Augment `Curriculum_Track_S1` with randomized proper nouns, items, and locations so `Track_S5`'s scratchpad (`-> State:`) generalizes beyond its initial 29-word lexicon.
3. **Single-Backbone Multi-Task Distillation:** Train one `512d` Rank-32 LoRA on a mixed batch (`25% track`, `25% math`, `20% logic`, `15% common`, `15% chat`) and fold it via `fold_lora_into_base()` into a single `~110 MB` adapter-free checkpoint.