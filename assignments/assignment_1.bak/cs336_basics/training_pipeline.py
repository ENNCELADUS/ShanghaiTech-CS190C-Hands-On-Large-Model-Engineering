from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .assignment1 import (
    BPETokenizer,
    get_batch,
    get_lr_cosine_schedule,
    get_tokenizer,
    gradient_clipping,
    multihead_self_attention,
    rmsnorm,
    rope,
    save_checkpoint,
    swiglu,
    train_bpe,
)

DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>"]


@dataclass
class ModelConfig:
    vocab_size: int
    context_length: int
    d_model: int
    num_layers: int
    num_heads: int
    d_ff: int
    rope_theta: float = 10000.0
    rmsnorm_eps: float = 1e-5


@dataclass
class TrainConfig:
    batch_size: int = 16
    train_steps: int = 100
    eval_interval: int = 20
    eval_batches: int = 10
    log_interval: int = 5
    max_learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_iters: int = 10
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    max_grad_norm: float = 1.0
    seed: int = 42
    sample_prompt: str = "Once upon a time"
    sample_every: int = 0
    sample_max_new_tokens: int = 64
    temperature: float = 0.8
    top_p: float = 0.95
    device: str | None = None


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu(x, self.w1.weight, self.w2.weight, self.w3.weight)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, context_length: int, rope_theta: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.context_length = context_length
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.output_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return multihead_self_attention(
            in_features=x,
            q_proj_weight=self.q_proj.weight,
            k_proj_weight=self.k_proj.weight,
            v_proj_weight=self.v_proj.weight,
            o_proj_weight=self.output_proj.weight,
            num_heads=self.num_heads,
            theta=self.rope_theta,
        )


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, context_length: int, rope_theta: float, eps: float):
        super().__init__()
        self.ln1 = RMSNorm(d_model, eps=eps)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, context_length, rope_theta)
        self.ln2 = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.context_length = config.context_length
        self.token_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    d_ff=config.d_ff,
                    context_length=config.context_length,
                    rope_theta=config.rope_theta,
                    eps=config.rmsnorm_eps,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.ln_final = RMSNorm(config.d_model, eps=config.rmsnorm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.shape[-1] > self.context_length:
            raise ValueError(f"Sequence length {token_ids.shape[-1]} exceeds context length {self.context_length}")
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        return self.lm_head(x)


def detect_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype_for_vocab_size(vocab_size: int) -> np.dtype:
    if vocab_size <= np.iinfo(np.uint16).max:
        return np.uint16
    return np.uint32


def save_tokenizer_artifact(
    output_path: str | Path,
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str],
) -> None:
    torch.save(
        {
            "vocab": vocab,
            "merges": merges,
            "special_tokens": special_tokens,
        },
        output_path,
    )


def load_tokenizer_artifact(input_path: str | Path) -> dict[str, Any]:
    return torch.load(input_path, map_location="cpu", weights_only=False)


def load_tokenizer(input_path: str | Path) -> BPETokenizer:
    artifact = load_tokenizer_artifact(input_path)
    return get_tokenizer(
        vocab=artifact["vocab"],
        merges=artifact["merges"],
        special_tokens=artifact["special_tokens"],
    )


def _split_raw_text(raw_text: str, valid_fraction: float, special_token: str) -> tuple[str, str]:
    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between 0 and 1")

    if special_token in raw_text:
        docs = [doc for doc in raw_text.split(special_token) if doc.strip()]
        if len(docs) < 2:
            split_at = max(1, int(len(raw_text) * (1 - valid_fraction)))
            return raw_text[:split_at], raw_text[split_at:]
        split_index = max(1, int(len(docs) * (1 - valid_fraction)))
        if split_index >= len(docs):
            split_index = len(docs) - 1
        train_text = special_token.join(docs[:split_index])
        valid_text = special_token.join(docs[split_index:])
        return train_text, valid_text

    split_at = max(1, int(len(raw_text) * (1 - valid_fraction)))
    newline_split = raw_text.rfind("\n", 0, split_at)
    if newline_split != -1:
        split_at = newline_split
    return raw_text[:split_at], raw_text[split_at:]


def _count_encoded_tokens(tokenizer: BPETokenizer, input_path: Path) -> int:
    with open(input_path, encoding="utf-8") as f:
        return sum(1 for _ in tokenizer.encode_iterable(f))


def encode_text_to_memmap(
    input_path: str | Path,
    tokenizer: BPETokenizer,
    output_path: str | Path,
    dtype: np.dtype,
) -> int:
    input_path = Path(input_path)
    output_path = Path(output_path)
    token_count = _count_encoded_tokens(tokenizer, input_path)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype=dtype, shape=(token_count,))

    write_index = 0
    with open(input_path, encoding="utf-8") as f:
        for token_id in tokenizer.encode_iterable(f):
            output[write_index] = token_id
            write_index += 1
    output.flush()
    return token_count


def prepare_dataset(
    train_text_path: str | Path,
    output_dir: str | Path,
    *,
    valid_text_path: str | Path | None = None,
    valid_fraction: float = 0.1,
    vocab_size: int = 2048,
    special_tokens: list[str] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    special_tokens = special_tokens or DEFAULT_SPECIAL_TOKENS

    train_text_path = Path(train_text_path)
    if valid_text_path is None:
        raw_text = train_text_path.read_text(encoding="utf-8")
        train_text, valid_text = _split_raw_text(raw_text, valid_fraction, special_tokens[0])
        train_split_path = output_dir / "train_split.txt"
        valid_split_path = output_dir / "valid_split.txt"
        train_split_path.write_text(train_text, encoding="utf-8")
        valid_split_path.write_text(valid_text, encoding="utf-8")
        train_source_path = train_split_path
        valid_source_path = valid_split_path
    else:
        train_source_path = train_text_path
        valid_source_path = Path(valid_text_path)

    vocab, merges = train_bpe(train_source_path, vocab_size=vocab_size, special_tokens=special_tokens)
    tokenizer_path = output_dir / "tokenizer.pt"
    save_tokenizer_artifact(tokenizer_path, vocab=vocab, merges=merges, special_tokens=special_tokens)
    tokenizer = get_tokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)

    dtype = _dtype_for_vocab_size(len(vocab))
    train_tokens_path = output_dir / "train.npy"
    valid_tokens_path = output_dir / "valid.npy"
    train_tokens = encode_text_to_memmap(train_source_path, tokenizer, train_tokens_path, dtype=dtype)
    valid_tokens = encode_text_to_memmap(valid_source_path, tokenizer, valid_tokens_path, dtype=dtype)

    metadata = {
        "train_text_path": str(train_source_path),
        "valid_text_path": str(valid_source_path),
        "train_tokens_path": str(train_tokens_path),
        "valid_tokens_path": str(valid_tokens_path),
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": len(vocab),
        "special_tokens": special_tokens,
        "train_token_count": train_tokens,
        "valid_token_count": valid_tokens,
        "dtype": np.dtype(dtype).name,
    }
    if metadata["train_token_count"] == 0 or metadata["valid_token_count"] == 0:
        raise ValueError("Prepared dataset must contain at least one token in both train and validation splits")
    (output_dir / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _loss_on_batch(model: TransformerLM, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


@torch.no_grad()
def evaluate_loss(
    model: TransformerLM,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
    eval_batches: int,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = get_batch(dataset, batch_size=batch_size, context_length=context_length, device=device)
        losses.append(_loss_on_batch(model, x, y).item())
    model.train()
    return float(np.mean(losses))


def save_run_config(output_dir: str | Path, model_config: ModelConfig, train_config: TrainConfig, data_dir: str | Path) -> None:
    payload = {
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "data_dir": str(data_dir),
    }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_run_config(output_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(output_dir) / "run_config.json").read_text(encoding="utf-8"))


def _apply_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    probs = F.softmax(logits / temperature, dim=-1)
    if 0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cumulative_probs > top_p
        remove_mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_indices.gather(-1, sampled)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_text(
    model: TransformerLM,
    tokenizer: BPETokenizer,
    prompt: str,
    *,
    device: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_p: float = 0.95,
    stop_token: str = "<|endoftext|>",
) -> str:
    model.eval()
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("Prompt must encode to at least one token")
    generated = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    stop_token_id = tokenizer.special_token_map.get(stop_token)

    for _ in range(max_new_tokens):
        logits = model(generated[:, -model.context_length :])
        next_token = sample_next_token(logits[:, -1, :], temperature=temperature, top_p=top_p)
        generated = torch.cat([generated, next_token], dim=-1)
        if stop_token_id is not None and next_token.item() == stop_token_id:
            break

    return tokenizer.decode(generated[0].tolist())


def train_model(
    data_dir: str | Path,
    output_dir: str | Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> dict[str, float]:
    torch.manual_seed(train_config.seed)
    np.random.seed(train_config.seed)
    device = detect_device(train_config.device)

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(output_dir, model_config=model_config, train_config=train_config, data_dir=data_dir)

    train_tokens = np.load(data_dir / "train.npy", mmap_mode="r")
    valid_tokens = np.load(data_dir / "valid.npy", mmap_mode="r")
    tokenizer = load_tokenizer(data_dir / "tokenizer.pt")

    model = TransformerLM(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.max_learning_rate,
        betas=(train_config.beta1, train_config.beta2),
        eps=train_config.eps,
        weight_decay=train_config.weight_decay,
    )

    best_val_loss = float("inf")
    last_train_loss = float("nan")
    start_time = time.time()

    for step in range(train_config.train_steps):
        learning_rate = get_lr_cosine_schedule(
            it=step,
            max_learning_rate=train_config.max_learning_rate,
            min_learning_rate=train_config.min_learning_rate,
            warmup_iters=train_config.warmup_iters,
            cosine_cycle_iters=train_config.train_steps,
        )
        _apply_learning_rate(optimizer, learning_rate)

        x, y = get_batch(
            train_tokens,
            batch_size=train_config.batch_size,
            context_length=model_config.context_length,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        loss = _loss_on_batch(model, x, y)
        loss.backward()
        gradient_clipping(model.parameters(), train_config.max_grad_norm)
        optimizer.step()
        last_train_loss = float(loss.item())

        if step % train_config.log_interval == 0:
            elapsed = time.time() - start_time
            print(
                f"step={step:04d} train_loss={last_train_loss:.4f} "
                f"lr={learning_rate:.6f} elapsed_s={elapsed:.1f}"
            )

        should_eval = (step + 1) % train_config.eval_interval == 0 or step == train_config.train_steps - 1
        if should_eval:
            val_loss = evaluate_loss(
                model,
                valid_tokens,
                batch_size=train_config.batch_size,
                context_length=model_config.context_length,
                device=device,
                eval_batches=train_config.eval_batches,
            )
            print(f"eval step={step + 1:04d} train_loss={last_train_loss:.4f} val_loss={val_loss:.4f}")

            checkpoint_path = output_dir / "latest_checkpoint.pt"
            save_checkpoint(model, optimizer, iteration=step + 1, out=checkpoint_path)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, iteration=step + 1, out=output_dir / "best_checkpoint.pt")

            if train_config.sample_every and (step + 1) % train_config.sample_every == 0:
                sample = generate_text(
                    model,
                    tokenizer,
                    prompt=train_config.sample_prompt,
                    device=device,
                    max_new_tokens=train_config.sample_max_new_tokens,
                    temperature=train_config.temperature,
                    top_p=train_config.top_p,
                )
                print(f"sample step={step + 1:04d}: {sample}")

    final_sample = generate_text(
        model,
        tokenizer,
        prompt=train_config.sample_prompt,
        device=device,
        max_new_tokens=train_config.sample_max_new_tokens,
        temperature=train_config.temperature,
        top_p=train_config.top_p,
    )
    print(f"final_sample: {final_sample}")
    return {
        "final_train_loss": last_train_loss,
        "best_val_loss": best_val_loss,
    }
