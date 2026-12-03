import copy, inspect, json, math, os, random, shutil, time
import torch
import torch.nn.functional as F
import gutenberg_chaotic_primordial_v0_3_3 as gcp

torch.set_num_threads(4)

BASE_CKPT = "Models/Logic_Stage4_100pct.pt"
INIT_ADAPTER = "Adapters/Track_S3_512d_LoRA.pt"
OUT_ADAPTER = "Adapters/Track_S4_Masked_512d_LoRA.pt"
ROUTER_ADAPTER = "Adapters/Expert_Tracking_FullLoRA.pt"
TRAIN_JSONL = "Curriculum_Track_S1/train/train_pool.jsonl"
EVAL_JSONL = "Curriculum_Track_S1/eval/heldout_32.jsonl"

STEPS = 320
BATCH_SIZE = 8
MAX_LEN = 104
LR = 2.5e-4
SEED = 2401

random.seed(SEED)
torch.manual_seed(SEED)

# 1. Load frozen 512d Logic base + inject rank-32 LoRA + warm-start from Track_S3
payload = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
tok_data = payload.get("tokenizer") or payload.get("tokenizer_state")
tok = gcp.tokenizer_from_dict(tok_data) if hasattr(gcp, "tokenizer_from_dict") else gcp.BPETokenizer.from_dict(tok_data)
cfg_dict = payload["model_config"]
cfg = gcp.ModelConfig(**{k: v for k, v in cfg_dict.items() if k in inspect.signature(gcp.ModelConfig).parameters})

model = gcp.GutenbergChaoticPrimordial(cfg, tokenizer=tok)
model.load_state_dict(payload["model_state_dict"], strict=True)

gcp.inject_lora_adapters(model, rank=32, alpha=64.0, dropout=0.05, target_modules="all")

template_ap = torch.load(INIT_ADAPTER, map_location="cpu", weights_only=False)
init_sd = template_ap.get("lora_state_dict") or template_ap.get("adapter_state_dict") or template_ap.get("model_state_dict")
model.load_state_dict(init_sd, strict=False)

# Unfreeze memory_gate parameters and open layers 4 & 5 (from ~0.048 sigmoid -> 0.50)
gate_params = []
for name, param in model.named_parameters():
    if "memory_gate" in name:
        param.requires_grad_(True)
        if "layers.4." in name or "layers.5." in name:
            with torch.no_grad():
                param.fill_(0.0)
        gate_params.append(param)

lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "memory_gate" not in n]
print(f"[MODEL READY] threads={torch.get_num_threads()} | lora_params={sum(p.numel() for p in lora_params):,} | gate_params={len(gate_params)}")

# 2. Tokenize all 3,168 training examples with span-weighted loss masks
eos_id = getattr(tok, "eos_id", getattr(tok, "eos_token_id", 2))
pad_id = getattr(tok, "pad_id", eos_id)

def encode_weighted(text):
    # Format: "[TRACK] Clue: ... -> State: <state> -> Question: ... -> Ans: <ans>"
    p_state = text.split("-> State:")[0] + "-> State:"
    rest1 = text.split("-> State:")[1]
    state_str = rest1.split("-> Question:")[0]          # includes leading space
    rest2 = "-> Question:" + rest1.split("-> Question:")[1]
    q_part = rest2.split("-> Ans:")[0] + "-> Ans:"
    ans_str = rest2.split("-> Ans:")[1]                 # includes leading space

    ids_p1 = [t for t in tok.encode(p_state) if t != eos_id]
    ids_s  = [t for t in tok.encode(state_str) if t != eos_id]
    ids_q  = [t for t in tok.encode(q_part) if t != eos_id]
    ids_a  = [t for t in tok.encode(ans_str) if t != eos_id] + [eos_id]

    ids = (ids_p1 + ids_s + ids_q + ids_a)[:MAX_LEN]
    # Weight targets heavily: 0.05 on input prompt/question, 1.0 on State values, 2.0 on Ans values
    w = ([0.05] * len(ids_p1) + [1.0] * len(ids_s) + [0.05] * len(ids_q) + [2.0] * len(ids_a))[:MAX_LEN]

    if len(ids) < MAX_LEN:
        pad_n = MAX_LEN - len(ids)
        ids = ids + [pad_id] * pad_n
        w = w + [0.0] * pad_n
    return ids, w

with open(TRAIN_JSONL, "r", encoding="utf-8") as f:
    raw_train = [json.loads(line)["text"].strip() for line in f if line.strip()]

dataset = [encode_weighted(r) for r in raw_train]
print(f"[DATASET TOKENIZED] {len(dataset)} full-coverage records (seq_len={MAX_LEN}, span-weighted)")

optimizer = torch.optim.AdamW([
    {"params": lora_params, "lr": LR, "weight_decay": 0.05},
    {"params": gate_params, "lr": 2e-3, "weight_decay": 0.0},
])

model.train()
t_start = time.time()
tot_tokens = 0

for step in range(1, STEPS + 1):
    # Cosine LR schedule with 20-step warmup
    if step <= 20:
        lr_mult = step / 20.0
    else:
        prog = (step - 20) / max(1, STEPS - 20)
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    optimizer.param_groups[0]["lr"] = LR * lr_mult
    optimizer.param_groups[1]["lr"] = 2e-3 * lr_mult

    batch = random.sample(dataset, BATCH_SIZE)
    x = torch.tensor([b[0][:-1] for b in batch], dtype=torch.long)
    y = torch.tensor([b[0][1:] for b in batch], dtype=torch.long)
    w = torch.tensor([b[1][1:] for b in batch], dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    tok_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view_as(w)
    loss = (tok_loss * w).sum() / w.sum().clamp_min(1e-6)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
    optimizer.step()

    tot_tokens += x.numel()
    if step == 1 or step % 40 == 0 or step == STEPS:
        elapsed = max(1e-3, time.time() - t_start)
        gates = [round(torch.sigmoid(lyr.memory_gate).item(), 3) for lyr in model.layers if getattr(lyr, "memory_gate", None) is not None]
        print(f"[step {step:03d}/{STEPS:03d}] weighted_loss={loss.item():.4f} | tok/s={tot_tokens/elapsed:.1f} | mem_gates={gates}")

# 3. Save adapter in exact v0_3_3 format (including updated memory_gate scalars)
save_payload = copy.deepcopy(template_ap)
trainable_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ("lora_" in k or "memory_gate" in k)}
if "lora_state_dict" in save_payload:
    save_payload["lora_state_dict"] = trainable_sd
elif "adapter_state_dict" in save_payload:
    save_payload["adapter_state_dict"] = trainable_sd
else:
    save_payload["model_state_dict"] = trainable_sd

torch.save(save_payload, OUT_ADAPTER)
shutil.copy2(OUT_ADAPTER, ROUTER_ADAPTER)
print(f"[SAVED] {OUT_ADAPTER} -> {ROUTER_ADAPTER}")

# 4. Evaluate on 16 unseen held-out probes (Exact State + End-to-End Ans + Oracle-State Ans)
model.eval()
max_seq = getattr(cfg, "max_seq_len", 128)

def gen(prompt, max_new_tokens=24, stop_markers=("\n",)):
    ids = [t for t in tok.encode(prompt) if t != eos_id]
    for _ in range(max_new_tokens):
        inp = torch.tensor([ids[-max_seq:]], dtype=torch.long)
        with torch.no_grad():
            out = model(inp)
            logits = out[0] if isinstance(out, tuple) else out
        next_id = int(torch.argmax(logits[0, -1, :]).item())
        if eos_id is not None and next_id == eos_id:
            break
        ids.append(next_id)
        text_out = tok.decode(ids)[len(prompt):]
        for sm in stop_markers:
            if sm in text_out:
                return text_out.split(sm)[0].strip()
    return tok.decode(ids)[len(prompt):].split("\n")[0].strip()

with open(EVAL_JSONL, "r", encoding="utf-8") as f:
    eval_rows = [json.loads(line)["text"] for line in f if line.strip()][:16]

state_ok, ans_ok, oracle_ok = 0, 0, 0
print("=" * 92)
print("[TRACKING STAGE 4 EVAL] 16 Unseen Held-Out Probes (Span-Masked + Memory Gates, threads=4)")
for i, row in enumerate(eval_rows, 1):
    p_state = row.split("-> State:")[0] + "-> State:"
    exp_state = row.split("-> State:")[1].split("-> Question:")[0].strip()
    q_part = row.split("-> Question:")[1].split("-> Ans:")[0].strip()
    exp_ans = row.split("-> Ans:")[1].strip()

    pred_state = gen(p_state, max_new_tokens=24, stop_markers=("-> Question:", "->", "\n"))
    p_ans = f"{p_state} {pred_state} -> Question: {q_part} -> Ans:"
    pred_ans = gen(p_ans, max_new_tokens=6, stop_markers=("\n", "->"))

    p_oracle = f"{p_state} {exp_state} -> Question: {q_part} -> Ans:"
    pred_oracle = gen(p_oracle, max_new_tokens=6, stop_markers=("\n", "->"))

    s_hit = (pred_state.strip() == exp_state)
    a_hit = (pred_ans.strip().lower() == exp_ans.lower())
    o_hit = (pred_oracle.strip().lower() == exp_ans.lower())
    state_ok += int(s_hit)
    ans_ok += int(a_hit)
    oracle_ok += int(o_hit)
    print(f"  [{i:02d}/16] State:{'OK' if s_hit else 'XX'} ({pred_state} | exp={exp_state}) -> Ans:{'OK' if a_hit else 'XX'} ({pred_ans} | exp={exp_ans}) [Oracle:{'OK' if o_hit else 'XX'}]")

print("=" * 92)
print(f"[TRACKING STAGE 4 SCORE] Exact State: {state_ok}/16 ({state_ok/16*100:.1f}%) | End-to-End Ans: {ans_ok}/16 ({ans_ok/16*100:.1f}%) | Oracle-State Ans: {oracle_ok}/16 ({oracle_ok/16*100:.1f}%)")
