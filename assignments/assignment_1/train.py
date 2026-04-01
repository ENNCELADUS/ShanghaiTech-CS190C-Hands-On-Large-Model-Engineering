from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cs336_basics.assignment1 import (
    cross_entropy,
    embedding,
    get_batch,
    get_lr_cosine_schedule,
    get_tokenizer,
    gradient_clipping,
    linear,
    rmsnorm,
    save_checkpoint,
    train_bpe,
    transformer_block,
)

DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>"]


@dataclass
class ModelConfig:
    vocab_size: int
    context_length: int = 64
    d_model: int = 64
    num_layers: int = 2
    num_heads: int = 4
    d_ff: int = 256
    rope_theta: float = 10_000.0
    eps: float = 1e-5


@dataclass
class TrainConfig:
    steps: int = 1000
    batch_size: int = 16
    eval_interval: int = 20
    eval_batches: int = 4
    max_learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_iters: int = 10
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    temperature: float = 0.8
    max_new_tokens: int = 80
    sample_prompt: str = "Once upon a time"
    device: str = "cuda"
    output_dir: str = "runs/minimal_train"


def _read_text(path: str | os.PathLike[str], max_chars: int | None) -> str:
    text = Path(path).read_text(encoding="utf-8")
    return text if max_chars is None else text[:max_chars]


def prepare_token_data(
    train_text_path: str | os.PathLike[str],
    valid_text_path: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: list[str] | None = None,
    max_train_chars: int | None = None,
    max_valid_chars: int | None = None,
):
    special_tokens = special_tokens or DEFAULT_SPECIAL_TOKENS
    train_text = _read_text(train_text_path, max_train_chars)
    valid_text = _read_text(valid_text_path, max_valid_chars)

    if not train_text.strip() or not valid_text.strip():
        raise ValueError("training and validation text must be non-empty")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tmp:
        tmp.write(train_text)
        tmp_path = tmp.name

    try:
        vocab, merges = train_bpe(
            input_path=tmp_path,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
        )
    finally:
        os.unlink(tmp_path)

    tokenizer = get_tokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)
    train_ids = np.asarray(tokenizer.encode(train_text), dtype=np.int64)
    valid_ids = np.asarray(tokenizer.encode(valid_text), dtype=np.int64)

    if len(train_ids) < 2 or len(valid_ids) < 2:
        raise ValueError("tokenized datasets must contain at least two tokens")

    return tokenizer, train_ids, valid_ids


def detect_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _init_weight(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(*shape) * 0.02)


class MinimalTransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.theta = config.rope_theta
        self.eps = config.eps

        self.ln1_weight = nn.Parameter(torch.ones(config.d_model))
        self.q_proj_weight = _init_weight(config.d_model, config.d_model)
        self.k_proj_weight = _init_weight(config.d_model, config.d_model)
        self.v_proj_weight = _init_weight(config.d_model, config.d_model)
        self.o_proj_weight = _init_weight(config.d_model, config.d_model)

        self.ln2_weight = nn.Parameter(torch.ones(config.d_model))
        self.w1_weight = _init_weight(config.d_ff, config.d_model)
        self.w2_weight = _init_weight(config.d_model, config.d_ff)
        self.w3_weight = _init_weight(config.d_ff, config.d_model)

    def forward(self, in_features: torch.Tensor) -> torch.Tensor:
        weights = {
            "ln1.weight": self.ln1_weight,
            "attn.q_proj.weight": self.q_proj_weight,
            "attn.k_proj.weight": self.k_proj_weight,
            "attn.v_proj.weight": self.v_proj_weight,
            "attn.output_proj.weight": self.o_proj_weight,
            "ln2.weight": self.ln2_weight,
            "ffn.w1.weight": self.w1_weight,
            "ffn.w2.weight": self.w2_weight,
            "ffn.w3.weight": self.w3_weight,
        }
        return transformer_block(
            in_features=in_features,
            weights=weights,
            num_heads=self.num_heads,
            theta=self.theta,
            eps=self.eps,
        )


class MinimalTransformerLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.config = config
        self.token_embeddings = _init_weight(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(MinimalTransformerBlock(config) for _ in range(config.num_layers))
        self.ln_final_weight = nn.Parameter(torch.ones(config.d_model))
        self.lm_head_weight = _init_weight(config.vocab_size, config.d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = embedding(weights=self.token_embeddings, token_ids=token_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = rmsnorm(hidden, weights=self.ln_final_weight, eps=self.config.eps)
        return linear(hidden, weights=self.lm_head_weight)


def evaluate_loss(
    model: MinimalTransformerLM,
    dataset: np.ndarray,
    config: ModelConfig,
    train_config: TrainConfig,
) -> float:
    model.eval()
    losses: list[float] = []

    with torch.no_grad():
        for _ in range(train_config.eval_batches):
            x, y = get_batch(
                dataset=dataset,
                batch_size=train_config.batch_size,
                context_length=config.context_length,
                device=train_config.device,
            )
            logits = model(x)
            loss = cross_entropy(
                inputs=logits.reshape(-1, config.vocab_size),
                targets=y.reshape(-1),
            )
            losses.append(float(loss.item()))

    model.train()
    return float(sum(losses) / len(losses))


def _sample_next_token(logits: torch.Tensor, temperature: float) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    scaled = logits / max(temperature, 1e-5)
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


def generate_text(
    model: MinimalTransformerLM,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    context_length: int,
    device: str,
    temperature: float = 0.8,
) -> str:
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("prompt must encode to at least one token")

    model.eval()
    generated = list(token_ids)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = generated[-context_length:]
            x = torch.tensor([context], dtype=torch.long, device=device)
            logits = model(x)[0, -1]
            generated.append(_sample_next_token(logits, temperature=temperature))

    return tokenizer.decode(generated)


def train_model(
    train_ids: np.ndarray,
    valid_ids: np.ndarray,
    tokenizer,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> dict[str, object]:
    model = MinimalTransformerLM(model_config).to(train_config.device)
    
    # 1. 初始化优化器 (Optimizer)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.max_learning_rate,
        weight_decay=train_config.weight_decay,
    )

    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float | int]] = []
    best_valid_loss = math.inf

    for step in range(1, train_config.steps + 1):
        # 2. 学习率调度 (Learning Rate Schedule)
        lr = get_lr_cosine_schedule(
            it=step - 1,
            max_learning_rate=train_config.max_learning_rate,
            min_learning_rate=train_config.min_learning_rate,
            warmup_iters=train_config.warmup_iters,
            cosine_cycle_iters=train_config.steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        # 3. 数据采样: 从训练分布中随机抽取一个 Mini-Batch 的序列片断 (x 为输入，y 为错位一位的实际预测目标)
        x, y = get_batch(
            dataset=train_ids,
            batch_size=train_config.batch_size,
            context_length=model_config.context_length,
            device=train_config.device,
        )
        
        # 4. 前向传播 (Forward Pass) & 计算损失 (Loss):
        # 得到模型的未归一化预测分数 (logits)，并将其和目标 token(y) 使用交叉熵损失函数计算误差
        logits = model(x)
        loss = cross_entropy(inputs=logits.reshape(-1, model_config.vocab_size), targets=y.reshape(-1))

        # 5. 反向传播与优化 (Backward Pass & Optimization):
        # 必须先清空上一轮累积的旧梯度 (zero_grad)，防止梯度累加影响当前轮次。
        optimizer.zero_grad(set_to_none=True)
        # 计算当前损失相对于各个网络参数梯度的偏导数
        loss.backward()
        
        # 6. 梯度裁剪 (Gradient Clipping): 将过大的梯度强行剪裁到一个最大常数范围内，防止梯度爆炸 (Exploding Gradients)
        gradient_clipping(model.parameters(), train_config.max_grad_norm)
        
        # 7. 步进优化器: 利用算出的梯度来更新网络参数
        optimizer.step()

        train_loss = float(loss.item())
        print(f"step={step:04d} train_loss={train_loss:.4f} lr={lr:.6f}")

        if step % train_config.eval_interval == 0 or step == train_config.steps:
            # 8. 模型评估与检验 (Evaluation & Checkpointing):
            # 每隔指定步骤切换到 evaluation 模式 (关闭 Dropout/参数更新)，并在验证集 (Validation Set) 上评估模型的真实泛化能力。
            valid_loss = evaluate_loss(model, valid_ids, model_config, train_config)
            print(f"step={step:04d} valid_loss={valid_loss:.4f}")
            history.append(
                {
                    "step": step,
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                }
            )
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    iteration=step,
                    out=output_dir / "best_checkpoint.pt",
                )

    sample_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=train_config.sample_prompt,
        max_new_tokens=train_config.max_new_tokens,
        context_length=model_config.context_length,
        device=train_config.device,
        temperature=train_config.temperature,
    )

    summary = {
        "device": train_config.device,
        "model_config": asdict(model_config),
        "train_config": asdict(train_config),
        "train_tokens": int(len(train_ids)),
        "valid_tokens": int(len(valid_ids)),
        "history": history,
        "best_valid_loss": best_valid_loss,
        "sample_text": sample_text,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("sample_text:")
    print(sample_text)
    print(f"summary written to {output_dir / 'summary.json'}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny transformer on a small local text slice.")
    parser.add_argument("--train-text", default="data/TinyStoriesV2-GPT4-train.txt")
    parser.add_argument("--valid-text", default="data/TinyStoriesV2-GPT4-valid.txt")
    parser.add_argument("--output-dir", default="runs/minimal_train")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-train-chars", type=int, default=120_000)
    parser.add_argument("--max-valid-chars", type=int, default=20_000)

    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=256)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)

    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--max-learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = detect_device(args.device)

    tokenizer, train_ids, valid_ids = prepare_token_data(
        train_text_path=args.train_text,
        valid_text_path=args.valid_text,
        vocab_size=args.vocab_size,
        max_train_chars=args.max_train_chars,
        max_valid_chars=args.max_valid_chars,
    )

    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    )
    train_config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        max_learning_rate=args.max_learning_rate,
        min_learning_rate=args.min_learning_rate,
        warmup_iters=args.warmup_iters,
        max_grad_norm=args.max_grad_norm,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        sample_prompt=args.prompt,
        device=device,
        output_dir=args.output_dir,
    )

    print(f"device={device} train_tokens={len(train_ids)} valid_tokens={len(valid_ids)}")
    train_model(
        train_ids=train_ids,
        valid_ids=valid_ids,
        tokenizer=tokenizer,
        model_config=model_config,
        train_config=train_config,
    )


if __name__ == "__main__":
    main()
