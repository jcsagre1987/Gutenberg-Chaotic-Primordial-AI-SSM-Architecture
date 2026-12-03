import copy, inspect, json, math, os, random, shutil, time
import torch
import torch.nn.functional as F
import gutenberg_chaotic_primordial_v0_3_3 as gcp

torch.set_num_threads(4)

BASE_CKPT = "Models/Logic_Stage4_100pct.pt"
INIT_ADAPTER = "Adapters/Track_S5_Polished_512d_LoRA.pt"
OUT_ADAPTER = "Adapters/Track_S9_Margin_512d_LoRA.pt"
ROUTER_ADAPTER = "Adapters/Expert_Tracking_FullLoRA.pt"
TRAIN_JSONL = "Curriculum_Track_S1/train/train_pool.jsonl"
EVAL_JSONL = "Curriculum_Track_S1/eval/heldout_32.jsonl"

STEPS = 240
BATCH_SIZE = 8
MAX_LEN = 112
LR = 9e-5
MARGIN = 2.5
MARGIN_WEIGHT = 0.6
SEED = 2901

random.seed(SEED)
torch.manual_seed(SEED)

# 1. Load frozen 512d Logic base + inject rank-32 LoRA + warm-start from Track_S5 (90.6% State)
payload = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
tok_data = payload.get("tokenizer") or payload.get("tokenizer_state")
tok = gcp.tokenizer_from_dict(tok_data) if hasattr(gcp, "tokenizer_from_dict") else gcp.BPETokenizer.from_dict(tok_data)
cfg_dict = payload["model_config"]
cfg = gcp.ModelConfig(**{k: v for k, v in cfg_dict.items() if k in inspect.signature(gcp.ModelConfig).parameters})

model = gcp.GutenbergChaoticPrimordial(cfg, tokenizer=tok)
model.load_state_dict(payload["model_state_dict"], strict=True)

gcp.inject_lora_adapters(model, rank=32, alpha=64.0, dropout=0.05, target_modules="all")

gate_params = []
for name, param in model.named_parameters():
    if "memory_gate" in name:
        param.requires_grad_(True)
        gate_params.append(param)

template_ap = torch.load(INIT_ADAPTER, map_location="cpu", weights_only=False)
init_sd = template_ap.get("lora_state_dict") or template_ap.get("adapter_state_dict") or template_ap.get("model_state_dict")
model.load_state_dict(init_sd, strict=False)

lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "memory_gate" not in n]
bos_id = getattr(tok, "bos_id", 1)
eos_id = getattr(tok, "eos_id", getattr(tok, "eos_token_id", 2))
pad_id = getattr(tok, "pad_id", 0)
eq_raw = [t for t in tok.encode("=") if t not in (bos_id, eos_id)]

def val_tokens_after_eq(val_str):
    raw = [t for t in tok.encode(f"={val_str.strip()}") if t not in (bos_id, eos_id)]
    if len(raw) > len(eq_raw) and raw[:len(eq_raw)] == eq_raw:
        return raw[len(eq_raw):]
    return [t for t in tok.encode(val_str.strip()) if t not in (bos_id, eos_id)]

def extract_target_entity(state_str, q_part, ans):
    pairs = [p.strip().split("=") for p in state_str.strip().split(",") if "=" in p]
    matching = [k.strip() for k, v in pairs if v.strip() == ans.strip()]
    for k in matching:
        if k in q_part:
            return k
    return matching[0] if matching else pairs[0][0].strip()

def is_distinct_target(text):
    st = text.split("-> State:")[1].split("-> Question:")[0].strip()
    ans = text.split("-> Ans:")[1].strip()
    vals = [p.strip().split("=")[1].strip() for p in st.split(",") if "=" in p]
    return len(set(vals)) > 1 and vals.count(ans) == 1

def prefix_len(full_ids, prefix_str):
    p_ids = tok.encode(prefix_str)
    if p_ids and p_ids[-1] == eos_id:
        p_ids = p_ids[:-1]
    k = 0
    limit = min(len(full_ids), len(p_ids))
    while k < limit and full_ids[k] == p_ids[k]:
        k += 1
    return k

def encode_margin_record(text):
    p_state = text.split("-> State:")[0] + "-> State:"
    rest1 = text.split("-> State:")[1]
    state_str = rest1.split("-> Question:")[0].strip()
    rest2 = "-> Question:" + rest1.split("-> Question:")[1]
    q_part = rest2.split("-> Ans:")[0].strip()
    ans = rest2.split("-> Ans:")[1].strip()
    target_ent = extract_target_entity(state_str, q_part, ans)

    s1 = p_state
    s2 = f"{s1} {state_str}"
    s3 = f"{s2} {q_part} -> Lookup:"
    s4 = f"{s3} {target_ent}="
    s5 = f"{s4}{ans} -> Ans: {ans}"

    ids = tok.encode(s5)
    assert bos_id not in ids[1:], f"Unexpected mid-sequence BOS in {ids}"

    b1 = prefix_len(ids, s1)
    b2 = prefix_len(ids, s2)
    b3 = prefix_len(ids, s3)
    b4 = prefix_len(ids, s4)

    # Balanced weights: State=2.5 (prevents scratchpad corruption), Key=1.5, Ans=2.5
    w = [0.05] * len(ids)
    for idx in range(b1, b2):
        w[idx] = 2.5
    for idx in range(b2, b3):
        w[idx] = 0.10
    for idx in range(b3, b4):
        w[idx] = 1.5
    for idx in range(b4, len(ids)):
        w[idx] = 2.5

    # Build diverging-subword margin targets at Lookup: <entity>=
    pairs = [p.strip().split("=") for p in state_str.split(",") if "=" in p]
    distractor_locs = list({v.strip() for _, v in pairs if v.strip() != ans})
    tgt_sub = val_tokens_after_eq(ans)
    margin_triples = []  # (logit_pos, tgt_tok_id, dist_tok_id)
    for d_loc in distractor_locs:
        dist_sub = val_tokens_after_eq(d_loc)
        for off in range(min(len(tgt_sub), len(dist_sub))):
            if tgt_sub[off] != dist_sub[off]:
                logit_pos = (b4 - 1) + off
                if 0 <= logit_pos < MAX_LEN - 1:
                    margin_triples.append((logit_pos, tgt_sub[off], dist_sub[off]))
                break

    ids = ids[:MAX_LEN]
    w = w[:MAX_LEN]
    if len(ids) < MAX_LEN:
        pad_n = MAX_LEN - len(ids)
        ids = ids + [pad_id] * pad_n
        w = w + [0.0] * pad_n
    return ids, w, margin_triples

with open(TRAIN_JSONL, "r", encoding="utf-8") as f:
    raw_train = [json.loads(line)["text"].strip() for line in f if line.strip()]

dataset = [encode_margin_record(r) for r in raw_train]
with_margins = sum(1 for d in dataset if len(d[2]) > 0)
print(f"[STAGE 9 READY] threads={torch.get_num_threads()} | records={len(dataset)} | margin_records={with_margins} | mid_bos=0")

optimizer = torch.optim.AdamW([
    {"params": lora_params, "lr": LR, "weight_decay": 0.05},
    {"params": gate_params, "lr": 3e-4, "weight_decay": 0.0},
])

model.train()
t_start = time.time()
tot_tokens = 0

for step in range(1, STEPS + 1):
    if step <= 15:
        lr_mult = step / 15.0
    else:
        prog = (step - 15) / max(1, STEPS - 15)
        lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    optimizer.param_groups[0]["lr"] = LR * lr_mult
    optimizer.param_groups[1]["lr"] = 3e-4 * lr_mult

    batch = random.sample(dataset, BATCH_SIZE)
    x = torch.tensor([b[0][:-1] for b in batch], dtype=torch.long)
    y = torch.tensor([b[0][1:] for b in batch], dtype=torch.long)
    w = torch.tensor([b[1][1:] for b in batch], dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    tok_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none").view_as(w)
    ce_loss = (tok_loss * w).sum() / w.sum().clamp_min(1e-6)

    # Diverging-subword distractor margin loss on Lookup: <entity>=
    m_terms = []
    for b_idx, (_, _, triples) in enumerate(batch):
        for pos, tgt_id, dist_id in triples:
            t_logit = logits[b_idx, pos, tgt_id]
            d_logit = logits[b_idx, pos, dist_id]
            m_terms.append(F.relu(d_logit - t_logit + MARGIN))
    m_loss = torch.stack(m_terms).mean() if m_terms else logits.new_tensor(0.0)

    loss = ce_loss + MARGIN_WEIGHT * m_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lora_params + gate_params, 1.0)
    optimizer.step()

    tot_tokens += x.numel()
    if step == 1 or step % 40 == 0 or step == STEPS:
        elapsed = max(1e-3, time.time() - t_start)
        gates = [round(torch.sigmoid(lyr.memory_gate).item(), 3) for lyr in model.layers if getattr(lyr, "memory_gate", None) is not None]
        print(f"[step {step:03d}/{STEPS:03d}] total={loss.item():.4f} (ce={ce_loss.item():.4f}, margin={m_loss.item():.4f}) | tok/s={tot_tokens/elapsed:.1f} | gates={gates}")

# 2. Save Stage 9 candidate checkpoint
save_payload = copy.deepcopy(template_ap)
trainable_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ("lora_" in k or "memory_gate" in k)}
if "lora_state_dict" in save_payload:
    save_payload["lora_state_dict"] = trainable_sd
elif "adapter_state_dict" in save_payload:
    save_payload["adapter_state_dict"] = trainable_sd
else:
    save_payload["model_state_dict"] = trainable_sd

torch.save(save_payload, OUT_ADAPTER)
print(f"[SAVED CANDIDATE] {OUT_ADAPTER}")

# 3. Evaluate on ALL 32 unseen held-out probes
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
    eval_rows = [json.loads(line)["text"] for line in f if line.strip()]

state_ok, key_ok, ans_ok, oracle_ok = 0, 0, 0, 0
dist_total, dist_ans_ok, dist_oracle_ok = 0, 0, 0

print("=" * 96)
print(f"[TRACKING STAGE 9 FULL EVAL] All {len(eval_rows)} Unseen Held-Out Probes (Balanced + Margin, threads=4)")
for i, row in enumerate(eval_rows, 1):
    p_state = row.split("-> State:")[0] + "-> State:"
    exp_state = row.split("-> State:")[1].split("-> Question:")[0].strip()
    q_part = row.split("-> Question:")[1].split("-> Ans:")[0].strip()
    exp_ans = row.split("-> Ans:")[1].strip()
    exp_key = extract_target_entity(exp_state, q_part, exp_ans)
    distinct = is_distinct_target(row)

    pred_state = gen(p_state, max_new_tokens=24, stop_markers=("-> Question:", "->", "\n"))
    p_lookup = f"{p_state} {pred_state} -> Question: {q_part} -> Lookup:"
    pred_key = gen(p_lookup, max_new_tokens=5, stop_markers=("=", "->", "\n")).strip()
    p_ans = f"{p_lookup} {pred_key}="
    pred_ans = gen(p_ans, max_new_tokens=6, stop_markers=("->", "\n"))

    p_oracle_lookup = f"{p_state} {exp_state} -> Question: {q_part} -> Lookup:"
    oracle_key = gen(p_oracle_lookup, max_new_tokens=5, stop_markers=("=", "->", "\n")).strip()
    pred_oracle = gen(f"{p_oracle_lookup} {oracle_key}=", max_new_tokens=6, stop_markers=("->", "\n"))

    s_hit = (pred_state.strip() == exp_state)
    k_hit = (pred_key == exp_key)
    a_hit = (pred_ans.strip().lower() == exp_ans.lower())
    o_hit = (pred_oracle.strip().lower() == exp_ans.lower())

    state_ok += int(s_hit)
    key_ok += int(k_hit)
    ans_ok += int(a_hit)
    oracle_ok += int(o_hit)
    if distinct:
        dist_total += 1
        dist_ans_ok += int(a_hit)
        dist_oracle_ok += int(o_hit)

    if i <= 12 or not (s_hit and a_hit):
        tag = "DISTINCT" if distinct else "SHARED  "
        print(f"  [{i:02d}/32] [{tag}] State:{'OK' if s_hit else 'XX'} ({pred_state}) | Key:{'OK' if k_hit else 'XX'} ({pred_key}={pred_ans} | exp={exp_key}={exp_ans}) [Oracle:{'OK' if o_hit else 'XX'}]")

n = len(eval_rows)
print("=" * 96)
print(f"[STAGE 9 OVERALL (N={n})]   Exact State: {state_ok}/{n} ({state_ok/n*100:.1f}%) | Key Extract: {key_ok}/{n} ({key_ok/n*100:.1f}%) | End-to-End Ans: {ans_ok}/{n} ({ans_ok/n*100:.1f}%) | Oracle-State Ans: {oracle_ok}/{n} ({oracle_ok/n*100:.1f}%)")
print(f"[STAGE 9 DISTINCT (N={dist_total})] End-to-End Ans: {dist_ans_ok}/{dist_total} ({dist_ans_ok/dist_total*100:.1f}%) | Oracle-State Ans: {dist_oracle_ok}/{dist_total} ({dist_oracle_ok/dist_total*100:.1f}%)")

# 4. Automatic Gate Check vs Stage 5 (State 29/32, Ans 24/32) & Stage 8 (State 17/32, Ans 26/32)
if (ans_ok > 26 and state_ok >= 27) or (ans_ok == 26 and state_ok >= 27):
    shutil.copy2(OUT_ADAPTER, ROUTER_ADAPTER)
    print(f"[GATE: IMPROVED] Promoted {OUT_ADAPTER} -> {ROUTER_ADAPTER} (State {state_ok}/32, Ans {ans_ok}/32, Oracle {oracle_ok}/32)")
elif ans_ok == 26 or (state_ok >= 28 and ans_ok >= 24):
    print(f"[GATE: STABLE - PAUSING] Kept existing {ROUTER_ADAPTER}; Stage 9 plateaued at State {state_ok}/32, Ans {ans_ok}/32 (Oracle {oracle_ok}/32).")
else:
    print(f"[GATE: DECLINED - PAUSING] Kept existing {ROUTER_ADAPTER}; Stage 9 scored State {state_ok}/32, Ans {ans_ok}/32 (Oracle {oracle_ok}/32) vs prior best (State 29/32, Ans 26/32).")
