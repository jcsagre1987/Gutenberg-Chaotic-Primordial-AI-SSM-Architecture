#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gutenberg Chaotic Primordial — Self-Contained AR & MQAR Benchmark Script.

Author: Juan Carlo Sagre
License: Apache-2.0

Copyright 2026 Juan Carlo Sagre

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Self-contained verification and synthetic evaluation suite for Single-Query
Associative Recall (AR) and Multi-Query Associative Recall (MQAR).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


ARCHITECTURE_NAME = "Gutenberg Chaotic Primordial"
ARCHITECTURE_VERSION = "0.1.4"
BENCHMARK_SUITE_VERSION = "1.0.0"
CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_NAME_PATTERN = re.compile(r"^Test(\d+)$")

PAD_TOKEN_ID = 0
DELIM_TOKEN_ID = 1
SPECIAL_TOKENS = 2


@dataclass(frozen=True)
class ModelConfig:
    """Serializable model configuration for reproducible checkpoint loading."""

    vocab_size: int = 64
    d_model: int = 64
    num_layers: int = 2
    state_size: int = 16
    memory_heads: int = 4
    dropout: float = 0.0
    use_associative_memory: bool = True

    def validate(self) -> None:
        if self.vocab_size < 6:
            raise ValueError("vocab_size must be at least 6 for AR/MQAR tasks")
        if self.d_model < 4:
            raise ValueError("d_model must be at least 4")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.state_size < 1:
            raise ValueError("state_size must be at least 1")
        if self.memory_heads < 1:
            raise ValueError("memory_heads must be at least 1")
        if self.d_model % self.memory_heads != 0:
            raise ValueError("d_model must be divisible by memory_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1)")


def _init_multi_timescale_log_decay(
    d_model: int,
    state_size: int,
    min_rate: float = 0.01,
    max_rate: float = 4.0,
) -> torch.Tensor:
    if state_size == 1:
        rates = torch.tensor([math.sqrt(min_rate * max_rate)], dtype=torch.float32)
    else:
        rates = torch.logspace(
            math.log10(min_rate),
            math.log10(max_rate),
            steps=state_size,
            dtype=torch.float32,
        )
    inv_softplus = torch.log(torch.expm1(rates))
    return inv_softplus.unsqueeze(0).expand(d_model, state_size).clone()


class SelectiveDiagonalSSM(nn.Module):
    """Input-selective diagonal SSM with exact zero-order-hold discretization."""

    def __init__(self, d_model: int, state_size: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.state_size = state_size
        self.log_decay = nn.Parameter(
            _init_multi_timescale_log_decay(d_model, state_size)
        )
        self.delta_projection = nn.Linear(d_model, d_model)
        self.input_projection = nn.Linear(d_model, state_size)
        self.read_projection = nn.Linear(d_model, state_size)
        self.output_scale = nn.Parameter(torch.ones(d_model))

    def forward(
        self,
        inputs: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, width = inputs.shape
        if width != self.d_model:
            raise ValueError(f"Expected d_model={self.d_model}, received {width}")

        expected_state_shape = (batch_size, self.d_model, self.state_size)
        if initial_state is None:
            state = inputs.new_zeros(expected_state_shape)
        else:
            state = initial_state.to(dtype=inputs.dtype)

        decay_rates = F.softplus(self.log_decay).to(dtype=inputs.dtype) + 1e-4
        deltas = F.softplus(self.delta_projection(inputs)) + 1e-4
        input_drives = torch.tanh(self.input_projection(inputs))
        readouts = torch.tanh(self.read_projection(inputs))

        decay_view = decay_rates.view(1, 1, self.d_model, self.state_size)
        scaled_decay = deltas.unsqueeze(-1) * decay_view
        transitions = torch.exp(-scaled_decay)
        forcing = inputs.unsqueeze(-1) * input_drives.unsqueeze(2)
        driven_inputs = (-torch.expm1(-scaled_decay) / decay_view) * forcing

        outputs: list[torch.Tensor] = []
        inv_sqrt_state = 1.0 / math.sqrt(self.state_size)

        for step in range(sequence_length):
            state = transitions[:, step] * state + driven_inputs[:, step]
            output = (state * readouts[:, step].unsqueeze(1)).sum(dim=-1) * inv_sqrt_state
            outputs.append(output)

        result = torch.stack(outputs, dim=1) * self.output_scale
        if return_state:
            return result, state
        return result


class SelectiveSSMBlock(nn.Module):
    """Pre-normalized SSM residual block."""

    def __init__(self, d_model: int, state_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveDiagonalSSM(d_model, state_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.dropout(self.ssm(self.norm(hidden)))


class DeltaRuleAssociativeMemory(nn.Module):
    """Causal multi-head fast-weight memory with read-before-write semantics."""

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.query_projection = nn.Linear(d_model, d_model)
        self.key_projection = nn.Linear(d_model, d_model)
        self.value_projection = nn.Linear(d_model, d_model)
        self.beta_projection = nn.Linear(d_model, num_heads)
        self.output_projection = nn.Linear(d_model, d_model)
        nn.init.constant_(self.beta_projection.bias, -2.0)

    def _project_inputs(
        self, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = hidden.shape
        shape = (batch_size, sequence_length, self.num_heads, self.head_dim)

        query = self.query_projection(hidden).view(shape).transpose(1, 2)
        key = self.key_projection(hidden).view(shape).transpose(1, 2)
        value = self.value_projection(hidden).view(shape).transpose(1, 2)
        query = F.normalize(query, p=2.0, dim=-1, eps=1e-6)
        key = F.normalize(key, p=2.0, dim=-1, eps=1e-6)
        value = torch.tanh(value)
        beta = torch.sigmoid(self.beta_projection(hidden)).transpose(1, 2)
        return query, key, value, beta

    def forward(
        self,
        hidden: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = hidden.shape
        state_shape = (batch_size, self.num_heads, self.head_dim, self.head_dim)
        if initial_state is None:
            memory_state = hidden.new_zeros(state_shape)
        else:
            memory_state = initial_state.to(dtype=hidden.dtype)

        query, key, value, beta = self._project_inputs(hidden)
        reads: list[torch.Tensor] = []

        for step in range(sequence_length):
            q_t = query[:, :, step, :]
            k_t = key[:, :, step, :]
            v_t = value[:, :, step, :]
            beta_t = beta[:, :, step].unsqueeze(-1).unsqueeze(-1)

            qk_t = torch.stack((q_t, k_t), dim=-2)
            read_and_pred = torch.matmul(qk_t, memory_state)
            read_t = read_and_pred[:, :, 0, :]
            predicted_value = read_and_pred[:, :, 1, :]
            reads.append(read_t)

            prediction_error = v_t - predicted_value
            memory_state = memory_state + beta_t * (
                k_t.unsqueeze(-1) * prediction_error.unsqueeze(-2)
            )

        read_sequence = torch.stack(reads, dim=2)
        read_sequence = read_sequence.transpose(1, 2).contiguous()
        read_sequence = read_sequence.view(batch_size, sequence_length, self.d_model)
        output = self.output_projection(read_sequence)
        if return_state:
            return output, memory_state
        return output


class GutenbergChaoticPrimordial(nn.Module):
    """Unified SSM + Delta-Rule Associative Memory prototype."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(
            self.token_embedding.weight, mean=0.0, std=1.0 / math.sqrt(config.d_model)
        )
        self.ssm_layers = nn.ModuleList(
            [
                SelectiveSSMBlock(config.d_model, config.state_size, config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        if config.use_associative_memory:
            self.memory_norm: Optional[nn.LayerNorm] = nn.LayerNorm(config.d_model)
            self.memory: Optional[DeltaRuleAssociativeMemory] = (
                DeltaRuleAssociativeMemory(config.d_model, config.memory_heads)
            )
            self.memory_gate: Optional[nn.Parameter] = nn.Parameter(torch.tensor(-3.0))
        else:
            self.memory_norm = None
            self.memory = None
            self.memory_gate = None

        self.final_norm = nn.LayerNorm(config.d_model)
        self.language_model_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.language_model_head.weight = self.token_embedding.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.token_embedding(input_ids)
        for layer in self.ssm_layers:
            hidden = layer(hidden)
        if (
            self.memory is not None
            and self.memory_norm is not None
            and self.memory_gate is not None
        ):
            memory_output = self.memory(self.memory_norm(hidden))
            hidden = hidden + torch.sigmoid(self.memory_gate) * memory_output
        hidden = self.final_norm(hidden)
        logits = self.language_model_head(hidden)

        if labels is None:
            return logits
        loss = F.cross_entropy(
            logits.reshape(-1, self.config.vocab_size),
            labels.reshape(-1).long(),
            ignore_index=-100,
        )
        return logits, loss


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this PyTorch build")
        return torch.device("cuda")
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device: {device_name}")


def _vocab_partitions(vocab_size: int, kv_pairs: int) -> tuple[int, int, int, int]:
    usable = vocab_size - SPECIAL_TOKENS
    num_keys = usable // 2
    num_vals = usable - num_keys
    if kv_pairs > num_keys or kv_pairs > num_vals:
        raise ValueError(
            f"kv_pairs={kv_pairs} exceeds disjoint key/value pool sizes "
            f"(keys={num_keys}, vals={num_vals}) for vocab_size={vocab_size}"
        )
    key_offset = SPECIAL_TOKENS
    val_offset = SPECIAL_TOKENS + num_keys
    return key_offset, num_keys, val_offset, num_vals


def generate_ar_batch(
    batch_size: int,
    vocab_size: int,
    kv_pairs: int,
    gap_len: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-Query Associative Recall (AR) with distractor delay gap.

    Sequence layout:
        [k_1, v_1, ..., k_K, v_K, PAD * gap_len, DELIM, k_query] -> target v_query
    """
    if gap_len < 0:
        raise ValueError("gap_len must be non-negative")
    key_offset, num_keys, val_offset, num_vals = _vocab_partitions(vocab_size, kv_pairs)

    sequences: list[torch.Tensor] = []
    for _ in range(batch_size):
        keys = torch.randperm(num_keys, generator=generator)[:kv_pairs] + key_offset
        vals = torch.randperm(num_vals, generator=generator)[:kv_pairs] + val_offset
        context = torch.stack((keys, vals), dim=1).reshape(-1)
        gap = torch.full((gap_len,), PAD_TOKEN_ID, dtype=torch.long)
        delim = torch.tensor([DELIM_TOKEN_ID], dtype=torch.long)
        q_idx = int(torch.randint(0, kv_pairs, (1,), generator=generator).item())
        query_pair = torch.tensor([keys[q_idx].item(), vals[q_idx].item()], dtype=torch.long)
        sequences.append(torch.cat((context, gap, delim, query_pair), dim=0))

    full_seq = torch.stack(sequences, dim=0)
    input_ids = full_seq[:, :-1]
    shifted_targets = full_seq[:, 1:]

    query_pos = torch.tensor([2 * kv_pairs + gap_len + 1], dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    labels[:, query_pos] = shifted_targets[:, query_pos]
    return input_ids.to(device), labels.to(device), query_pos.to(device)


def generate_mqar_batch(
    batch_size: int,
    vocab_size: int,
    kv_pairs: int,
    num_queries: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-Query Associative Recall (MQAR) batch generator.

    Sequence layout:
        [k_1, v_1, ..., k_K, v_K, DELIM, k_q1, v_q1, ..., k_qQ, v_qQ]
    Loss and accuracy are evaluated strictly at the query key positions k_qi -> v_qi.
    """
    if num_queries < 1:
        raise ValueError("num_queries must be at least 1")
    key_offset, num_keys, val_offset, num_vals = _vocab_partitions(vocab_size, kv_pairs)

    sequences: list[torch.Tensor] = []
    for _ in range(batch_size):
        keys = torch.randperm(num_keys, generator=generator)[:kv_pairs] + key_offset
        vals = torch.randperm(num_vals, generator=generator)[:kv_pairs] + val_offset
        context = torch.stack((keys, vals), dim=1).reshape(-1)
        delim = torch.tensor([DELIM_TOKEN_ID], dtype=torch.long)

        if num_queries <= kv_pairs:
            q_indices = torch.randperm(kv_pairs, generator=generator)[:num_queries]
        else:
            q_indices = torch.randint(0, kv_pairs, (num_queries,), generator=generator)

        q_keys = keys[q_indices]
        q_vals = vals[q_indices]
        queries = torch.stack((q_keys, q_vals), dim=1).reshape(-1)
        sequences.append(torch.cat((context, delim, queries), dim=0))

    full_seq = torch.stack(sequences, dim=0)
    input_ids = full_seq[:, :-1]
    shifted_targets = full_seq[:, 1:]

    start = 2 * kv_pairs + 1
    end = start + 2 * num_queries
    query_pos = torch.arange(start, end, step=2, dtype=torch.long)
    labels = torch.full_like(input_ids, -100)
    labels[:, query_pos] = shifted_targets[:, query_pos]
    return input_ids.to(device), labels.to(device), query_pos.to(device)


@torch.no_grad()
def evaluate_recall(
    model: GutenbergChaoticPrimordial,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    query_pos: torch.Tensor,
) -> tuple[float, float]:
    """Compute cross-entropy loss and exact-match top-1 accuracy on query slots."""
    was_training = model.training
    model.eval()
    logits, loss = model(input_ids, labels=labels)
    query_logits = logits[:, query_pos, :]
    query_targets = labels[:, query_pos]
    predictions = query_logits.argmax(dim=-1)
    accuracy = float((predictions == query_targets).float().mean().item())
    if was_training:
        model.train()
    return float(loss.item()), accuracy


@torch.no_grad()
def inspect_sample_recall(
    model: GutenbergChaoticPrimordial,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    query_pos: torch.Tensor,
    kv_pairs: int,
) -> dict[str, Any]:
    """Decode sequence 0 of the validation batch into human-readable key-value recall."""
    model.eval()
    logits = model(input_ids[:1])
    seq_in = input_ids[0].tolist()
    context_pairs = [
        [int(seq_in[2 * i]), int(seq_in[2 * i + 1])] for i in range(kv_pairs)
    ]
    q_positions = query_pos.tolist()
    query_keys = [int(seq_in[pos]) for pos in q_positions]
    expected_values = [int(labels[0, pos].item()) for pos in q_positions]
    predicted_values = [int(logits[0, pos].argmax(dim=-1).item()) for pos in q_positions]
    matches = [pred == exp for pred, exp in zip(predicted_values, expected_values)]
    return {
        "context_kv_pairs": context_pairs,
        "query_keys": query_keys,
        "expected_values": expected_values,
        "predicted_values": predicted_values,
        "per_query_match": matches,
        "sample_accuracy": round(sum(matches) / max(len(matches), 1), 4),
    }


def train_and_eval_trial(
    task: str,
    config: ModelConfig,
    kv_pairs: int,
    num_queries: int,
    gap_len: int,
    steps: int,
    batch_size: int,
    val_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[GutenbergChaoticPrimordial, dict[str, Any]]:
    """Run an online AR or MQAR training + held-out validation trial."""
    set_reproducible_seed(seed)
    model = GutenbergChaoticPrimordial(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train_gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    val_gen = torch.Generator(device="cpu").manual_seed(seed + 9999)

    def _sample(gen: torch.Generator, b_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if task == "ar":
            return generate_ar_batch(b_size, config.vocab_size, kv_pairs, gap_len, gen, device)
        if task == "mqar":
            return generate_mqar_batch(b_size, config.vocab_size, kv_pairs, num_queries, gen, device)
        raise ValueError(f"Unsupported task: {task}")

    val_inputs, val_labels, val_query_pos = _sample(val_gen, val_size)
    _, _, _, num_vals = _vocab_partitions(config.vocab_size, kv_pairs)
    chance_accuracy = 1.0 / num_vals

    init_val_loss, init_val_acc = evaluate_recall(model, val_inputs, val_labels, val_query_pos)

    loss_milestones: list[dict[str, Any]] = []
    checkpoint_interval = max(1, steps // 5)
    started = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        batch_inputs, batch_labels, _ = _sample(train_gen, batch_size)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(batch_inputs, labels=batch_labels)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % checkpoint_interval == 0 or step == steps:
            v_loss, v_acc = evaluate_recall(model, val_inputs, val_labels, val_query_pos)
            loss_milestones.append(
                {
                    "step": step,
                    "train_loss": round(float(loss.detach().item()), 4),
                    "val_query_loss": round(v_loss, 4),
                    "val_query_accuracy": round(v_acc, 4),
                }
            )

    elapsed_seconds = time.perf_counter() - started
    final_val_loss, final_val_acc = evaluate_recall(model, val_inputs, val_labels, val_query_pos)
    sample_trace = inspect_sample_recall(
        model, val_inputs, val_labels, val_query_pos, kv_pairs
    )

    memory_gate_val = (
        round(float(torch.sigmoid(model.memory_gate).item()), 4)
        if model.memory_gate is not None
        else None
    )

    metrics = {
        "task": task,
        "use_associative_memory": config.use_associative_memory,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "sequence_length": int(val_inputs.shape[1]),
        "kv_pairs": kv_pairs,
        "num_queries": 1 if task == "ar" else num_queries,
        "gap_len": gap_len if task == "ar" else 0,
        "steps": steps,
        "batch_size": batch_size,
        "val_size": val_size,
        "learning_rate": lr,
        "chance_accuracy": round(chance_accuracy, 4),
        "initial_val_query_loss": round(init_val_loss, 4),
        "final_val_query_loss": round(final_val_loss, 4),
        "initial_val_query_accuracy": round(init_val_acc, 4),
        "final_val_query_accuracy": round(final_val_acc, 4),
        "final_memory_gate_sigmoid": memory_gate_val,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "progress": loss_milestones,
        "held_out_sample_trace": sample_trace,
    }
    return model, metrics


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _next_checkpoint_id(models_dir: Path, reports_dir: Path) -> str:
    max_index = 0
    for directory, suffix in ((models_dir, ".pt"), (reports_dir, ".json")):
        if not directory.is_dir():
            continue
        for entry in directory.iterdir():
            if not entry.is_file() or entry.suffix != suffix:
                continue
            match = CHECKPOINT_NAME_PATTERN.match(entry.stem)
            if match is not None:
                max_index = max(max_index, int(match.group(1)))
    return f"Test{max_index + 1:02d}"


def save_checkpoint_with_report(
    model: GutenbergChaoticPrimordial,
    output_root: Path,
    seed: int,
    run_metadata: dict[str, Any],
) -> tuple[Path, Path, str]:
    """Save sequential TestXX.pt and TestXX.json atomically."""
    output_root = output_root.expanduser().resolve()
    models_dir = output_root / "Models"
    reports_dir = output_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    run_id = _next_checkpoint_id(models_dir, reports_dir)
    saved_at_utc = datetime.now(timezone.utc).isoformat()
    checkpoint_path = models_dir / f"{run_id}.pt"
    report_path = reports_dir / f"{run_id}.json"
    tmp_ckpt: Optional[Path] = None

    checkpoint_payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "architecture_name": ARCHITECTURE_NAME,
        "architecture_version": ARCHITECTURE_VERSION,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "seed": int(seed),
        "saved_at_utc": saved_at_utc,
        "environment": {
            "python": sys.version,
            "pytorch": str(torch.__version__),
            "platform": platform.platform(),
        },
        "run_metadata": run_metadata,
    }

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=models_dir,
            prefix=f".{run_id}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_ckpt = Path(handle.name)
        torch.save(checkpoint_payload, tmp_ckpt)
        with tmp_ckpt.open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        if checkpoint_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing checkpoint: {checkpoint_path}")
        os.replace(tmp_ckpt, checkpoint_path)
        tmp_ckpt = None
    except Exception:
        if tmp_ckpt is not None:
            tmp_ckpt.unlink(missing_ok=True)
        raise

    checkpoint_hash = sha256_file(checkpoint_path)
    report_payload = {
        "report_schema_version": 1,
        "run_id": run_id,
        "saved_at_utc": saved_at_utc,
        "architecture_name": ARCHITECTURE_NAME,
        "architecture_version": ARCHITECTURE_VERSION,
        "benchmark_suite_version": BENCHMARK_SUITE_VERSION,
        "model_config": asdict(model.config),
        "seed": int(seed),
        "environment": checkpoint_payload["environment"],
        "run_metadata": run_metadata,
        "checkpoint": {
            "path": str(checkpoint_path.relative_to(output_root)),
            "sha256": checkpoint_hash,
            "bytes": checkpoint_path.stat().st_size,
            "saved": True,
        },
        "report_status": "complete",
    }
    _atomic_write_json(report_path, report_payload)
    return checkpoint_path, report_path, checkpoint_hash


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{ARCHITECTURE_NAME} AR / MQAR Self-Contained Test Suite"
    )
    parser.add_argument(
        "--task",
        choices=("mqar", "ar", "ablation"),
        default="mqar",
        help="default 'mqar': Multi-Query AR; 'ar': Single-Query AR with gap; 'ablation': Full vs SSM-only MQAR",
    )
    parser.add_argument("--kv-pairs", type=int, default=6, help="number of key-value pairs per sequence")
    parser.add_argument("--queries", type=int, default=6, help="number of queries per sequence in MQAR")
    parser.add_argument("--gap-len", type=int, default=8, help="distractor filler length in single-query AR")
    parser.add_argument("--vocab-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--state-size", type=int, default=16)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="skip saving TestXX.pt and TestXX.json artifacts",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.threads < 1:
            raise ValueError("--threads must be at least 1")
        torch.set_num_threads(args.threads)
        device = resolve_device(args.device)

        base_config = ModelConfig(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            num_layers=args.layers,
            state_size=args.state_size,
            memory_heads=args.heads,
            dropout=0.0,
            use_associative_memory=True,
        )

        if args.task == "ablation":
            full_model, full_metrics = train_and_eval_trial(
                task="mqar",
                config=base_config,
                kv_pairs=args.kv_pairs,
                num_queries=args.queries,
                gap_len=args.gap_len,
                steps=args.steps,
                batch_size=args.batch_size,
                val_size=args.val_size,
                lr=args.lr,
                seed=args.seed,
                device=device,
            )
            ssm_only_config = ModelConfig(
                vocab_size=args.vocab_size,
                d_model=args.d_model,
                num_layers=args.layers,
                state_size=args.state_size,
                memory_heads=args.heads,
                dropout=0.0,
                use_associative_memory=False,
            )
            _, ssm_only_metrics = train_and_eval_trial(
                task="mqar",
                config=ssm_only_config,
                kv_pairs=args.kv_pairs,
                num_queries=args.queries,
                gap_len=args.gap_len,
                steps=args.steps,
                batch_size=args.batch_size,
                val_size=args.val_size,
                lr=args.lr,
                seed=args.seed,
                device=device,
            )
            accuracy_gain = round(
                full_metrics["final_val_query_accuracy"]
                - ssm_only_metrics["final_val_query_accuracy"],
                4,
            )
            passed = full_metrics["final_val_query_accuracy"] > max(
                0.5, full_metrics["chance_accuracy"] * 3.0
            )
            output: dict[str, Any] = {
                "architecture_version": ARCHITECTURE_VERSION,
                "benchmark_suite_version": BENCHMARK_SUITE_VERSION,
                "device": str(device),
                "mode": "mqar_ablation",
                "status": "PASS" if passed else "BELOW_THRESHOLD",
                "memory_accuracy_gain": accuracy_gain,
                "full_model_with_memory": full_metrics,
                "ssm_only_baseline": ssm_only_metrics,
            }
            primary_model = full_model
        else:
            primary_model, metrics = train_and_eval_trial(
                task=args.task,
                config=base_config,
                kv_pairs=args.kv_pairs,
                num_queries=args.queries,
                gap_len=args.gap_len,
                steps=args.steps,
                batch_size=args.batch_size,
                val_size=args.val_size,
                lr=args.lr,
                seed=args.seed,
                device=device,
            )
            passed = metrics["final_val_query_accuracy"] > max(
                0.5, metrics["chance_accuracy"] * 3.0
            )
            output = {
                "architecture_version": ARCHITECTURE_VERSION,
                "benchmark_suite_version": BENCHMARK_SUITE_VERSION,
                "device": str(device),
                "mode": args.task,
                "status": "PASS" if passed else "BELOW_THRESHOLD",
                "results": metrics,
            }

        if not args.no_save:
            ckpt_path, report_path, ckpt_hash = save_checkpoint_with_report(
                model=primary_model,
                output_root=args.output_root,
                seed=args.seed,
                run_metadata=output,
            )
            output["checkpoint_path"] = str(ckpt_path)
            output["report_path"] = str(report_path)
            output["checkpoint_sha256"] = ckpt_hash

        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if passed else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())