from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import IO, BinaryIO, Any

import numpy as np
import numpy.typing as npt
import regex
import tiktoken
import torch
from torch import Tensor

GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def linear(
    in_features: Tensor,
    weights: Tensor,
) -> Tensor:
    return (in_features.unsqueeze(-2) * weights).sum(dim=-1)


def embedding(
    weights: Tensor,
    token_ids: Tensor,
) -> Tensor:
    flat_token_ids = token_ids.reshape(-1)
    vocab_positions = torch.arange(weights.shape[0], device=token_ids.device)
    selectors = (flat_token_ids.unsqueeze(-1) == vocab_positions).to(dtype=weights.dtype)
    embedded = (selectors.unsqueeze(-1) * weights.unsqueeze(0)).sum(dim=-2)
    return embedded.reshape(*token_ids.shape, weights.shape[-1])


def silu(in_features: Tensor) -> Tensor:
    return in_features * torch.sigmoid(in_features)


def swiglu(
    in_features: Tensor,
    w1_weight: Tensor,
    w2_weight: Tensor,
    w3_weight: Tensor,
) -> Tensor:
    gate = silu(linear(in_features, w1_weight))
    value = linear(in_features, w3_weight)
    return linear(gate * value, w2_weight)


def softmax(in_features: Tensor, dim: int) -> Tensor:
    shifted = in_features - in_features.max(dim=dim, keepdim=True).values
    exp = torch.exp(shifted)
    return exp / exp.sum(dim=dim, keepdim=True)


def cross_entropy(inputs: Tensor, targets: Tensor) -> Tensor:
    log_probs = inputs - torch.logsumexp(inputs, dim=-1, keepdim=True)
    return -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).mean()


def rmsnorm(in_features: Tensor, weights: Tensor, eps: float) -> Tensor:
    rms = torch.rsqrt(torch.mean(in_features * in_features, dim=-1, keepdim=True) + eps)
    return in_features * rms * weights


def _causal_mask(
    query_length: int,
    key_length: int,
    device: torch.device,
) -> Tensor:
    query_positions = torch.arange(query_length, device=device).unsqueeze(-1)
    key_positions = torch.arange(key_length, device=device).unsqueeze(0)
    return key_positions <= query_positions


def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    d_k = q.shape[-1]
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        attn_scores = attn_scores.masked_fill(~mask, torch.finfo(attn_scores.dtype).min)
    attn_probs = softmax(attn_scores, dim=-1)
    return torch.matmul(attn_probs, v)


def _split_heads(x: Tensor, num_heads: int) -> Tensor:
    *batch_dims, seq_len, d_model = x.shape
    head_dim = d_model // num_heads
    return x.view(*batch_dims, seq_len, num_heads, head_dim).movedim(-2, -3)


def _merge_heads(x: Tensor) -> Tensor:
    *batch_dims, num_heads, seq_len, head_dim = x.shape
    return x.movedim(-3, -2).reshape(*batch_dims, seq_len, num_heads * head_dim)


def _rope_cache(
    d_k: int,
    theta: float,
    token_positions: Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    if d_k % 2 != 0:
        raise ValueError("RoPE requires an even head dimension")
    
    # 1. 计算逆频率: 根据 RoPE 公式对每一对特征维度计算基础频率:(d_k // 2,)
    inv_freq = theta ** (-torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
    
    # 2. 计算每个位置的角度 (Angles): 将每个 token 的绝对位置乘以频率
    # token_positions 形状: (seq_len,)，结果 angles 形状: (seq_len, d_k // 2)
    angles = token_positions.to(device=device, dtype=torch.float32).unsqueeze(-1) * inv_freq
    
    # 3. 预先计算出角度矩阵的 cos 和 sin 值，以便在正向传播时重复使用，提升计算效率
    cos = torch.cos(angles).to(dtype=dtype)
    sin = torch.sin(angles).to(dtype=dtype)
    return cos, sin


def rope(
    in_query_or_key: Tensor,
    theta: float,
    token_positions: Tensor,
) -> Tensor:
    d_k = in_query_or_key.shape[-1]
    cos, sin = _rope_cache(
        d_k=d_k,
        theta=theta,
        token_positions=token_positions,
        device=in_query_or_key.device,
        dtype=in_query_or_key.dtype,
    )
    
    # 4. 对齐维度: 将缓存好的 2D cos/sin 形状变成像 in_query_or_key 这样的 4D 形状 (batch_size, num_heads, seq_len, head_dim)
    # 因为我们只需要沿着 seq_len (-2) 和 head_dim (-1) 计算
    while cos.ndim < in_query_or_key.ndim - 1:
        cos = cos.unsqueeze(-3)
        sin = sin.unsqueeze(-3)

    # 5. 按照原论文的方法，把特征沿着最后一维按照奇偶性分隔提取开
    x_even = in_query_or_key[..., ::2]   # 取出所有偶数下标特征 (0, 2, 4...)
    x_odd = in_query_or_key[..., 1::2]   # 取出所有奇数下标特征 (1, 3, 5...)
    
    # 6. 计算 2D 平面上的二维旋转矩阵乘法
    # RoPE 将 [x_even, x_odd] 视作一个二维复数或二维向量，并乘以旋转矩阵
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    
    # 7. 把偶数和奇数的结果重新贴合，并在最后一个维度上摊平 (flatten) 返回原始的 d_k 维度形式
    stacked = torch.stack((rotated_even, rotated_odd), dim=-1)
    return stacked.flatten(start_dim=-2)


def multihead_self_attention(
    in_features: Tensor,
    q_proj_weight: Tensor,
    k_proj_weight: Tensor,
    v_proj_weight: Tensor,
    o_proj_weight: Tensor,
    num_heads: int,
    theta: float | None = None,
    token_positions: Tensor | None = None,
) -> Tensor:
    q = _split_heads(linear(in_features, q_proj_weight), num_heads)
    k = _split_heads(linear(in_features, k_proj_weight), num_heads)
    v = _split_heads(linear(in_features, v_proj_weight), num_heads)

    if theta is not None:
        if token_positions is None:
            token_positions = torch.arange(in_features.shape[-2], device=in_features.device)
        q = rope(q, theta=theta, token_positions=token_positions)
        k = rope(k, theta=theta, token_positions=token_positions)

    causal = _causal_mask(
        query_length=in_features.shape[-2],
        key_length=in_features.shape[-2],
        device=in_features.device,
    )
    while causal.ndim < q.ndim - 1:
        causal = causal.unsqueeze(0)

    attended = scaled_dot_product_attention(q, k, v, mask=causal)
    return linear(_merge_heads(attended), o_proj_weight)


def transformer_block(
    in_features: Tensor,
    weights: dict[str, Tensor],
    num_heads: int,
    theta: float,
    eps: float = 1e-5,
) -> Tensor:
    normed = rmsnorm(in_features, weights["ln1.weight"], eps=eps)
    attn_out = multihead_self_attention(
        normed,
        q_proj_weight=weights["attn.q_proj.weight"],
        k_proj_weight=weights["attn.k_proj.weight"],
        v_proj_weight=weights["attn.v_proj.weight"],
        o_proj_weight=weights["attn.output_proj.weight"],
        num_heads=num_heads,
        theta=theta,
    )
    residual = in_features + attn_out
    ffn_in = rmsnorm(residual, weights["ln2.weight"], eps=eps)
    ffn_out = swiglu(
        ffn_in,
        w1_weight=weights["ffn.w1.weight"],
        w2_weight=weights["ffn.w2.weight"],
        w3_weight=weights["ffn.w3.weight"],
    )
    return residual + ffn_out


def transformer_lm(
    in_indices: Tensor,
    weights: dict[str, Tensor],
    num_layers: int,
    num_heads: int,
    rope_theta: float,
    eps: float = 1e-5,
) -> Tensor:
    hidden = embedding(weights["token_embeddings.weight"], in_indices)
    for layer_idx in range(num_layers):
        layer_weights = {
            key.replace(f"layers.{layer_idx}.", ""): value
            for key, value in weights.items()
            if key.startswith(f"layers.{layer_idx}.")
        }
        hidden = transformer_block(hidden, layer_weights, num_heads=num_heads, theta=rope_theta, eps=eps)
    hidden = rmsnorm(hidden, weights["ln_final.weight"], eps=eps)
    return linear(hidden, weights["lm_head.weight"])


def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[Tensor, Tensor]:
    max_start = len(dataset) - context_length
    starts = torch.randint(0, max_start, (batch_size,))
    x = np.stack([dataset[start : start + context_length] for start in starts.tolist()])
    y = np.stack([dataset[start + 1 : start + context_length + 1] for start in starts.tolist()])
    return (
        torch.as_tensor(x, dtype=torch.long, device=device),
        torch.as_tensor(y, dtype=torch.long, device=device),
    )


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    torch.nn.utils.clip_grad_norm_(parameters, max_l2_norm)


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:
        return min_learning_rate
    decay_ratio = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_learning_rate + coeff * (max_learning_rate - min_learning_rate)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
        },
        out,
    )


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    checkpoint = torch.load(src, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["iteration"])


def _split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    if not special_tokens:
        return [text]
    pattern = "|".join(regex.escape(token) for token in sorted(special_tokens, key=len, reverse=True))
    return [piece for piece in regex.split(pattern, text) if piece]


def _pretokenize(text: str, special_tokens: list[str]) -> Counter[tuple[int, ...]]:
    word_freqs: Counter[tuple[int, ...]] = Counter()
    for chunk in _split_on_special_tokens(text, special_tokens):
        for match in regex.finditer(GPT2_PATTERN, chunk):
            token_bytes = tuple(match.group(0).encode("utf-8"))
            if token_bytes:
                word_freqs[token_bytes] += 1
    return word_freqs


def _word_pair_counts(word: tuple[int, ...]) -> Counter[tuple[int, int]]:
    return Counter(zip(word, word[1:]))


def _merge_word(word: tuple[int, ...], pair: tuple[int, int], new_token_id: int) -> tuple[int, ...]:
    merged: list[int] = []
    idx = 0
    while idx < len(word):
        if idx + 1 < len(word) and word[idx] == pair[0] and word[idx + 1] == pair[1]:
            merged.append(new_token_id)
            idx += 2
        else:
            merged.append(word[idx])
            idx += 1
    return tuple(merged)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    with open(input_path, encoding="utf-8") as f:
        training_data = f.read()

    mergeable_vocab_size = vocab_size - len(special_tokens)
    if mergeable_vocab_size < 256:
        raise ValueError("vocab_size must leave room for the 256 byte values")

    token_bytes: list[bytes] = [bytes([i]) for i in range(256)]
    merges: list[tuple[bytes, bytes]] = []

    word_freqs = _pretokenize(training_data, special_tokens)
    pair_freqs: Counter[tuple[int, int]] = Counter()
    pair_to_words: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)

    for word, freq in word_freqs.items():
        for pair, count in _word_pair_counts(word).items():
            pair_freqs[pair] += count * freq
            pair_to_words[pair].add(word)

    while len(token_bytes) < mergeable_vocab_size and pair_freqs:
        best_pair = max(
            pair_freqs,
            key=lambda pair: (pair_freqs[pair], token_bytes[pair[0]], token_bytes[pair[1]]),
        )
        left_bytes = token_bytes[best_pair[0]]
        right_bytes = token_bytes[best_pair[1]]
        new_token_id = len(token_bytes)
        token_bytes.append(left_bytes + right_bytes)
        merges.append((left_bytes, right_bytes))

        affected_words = list(pair_to_words.pop(best_pair, set()))
        merged_updates: Counter[tuple[int, ...]] = Counter()
        for old_word in affected_words:
            freq = word_freqs.pop(old_word, 0)
            if freq == 0:
                continue
            for pair, count in _word_pair_counts(old_word).items():
                pair_freqs[pair] -= count * freq
                if pair_freqs[pair] <= 0:
                    pair_freqs.pop(pair, None)
                pair_to_words[pair].discard(old_word)
                if not pair_to_words[pair]:
                    pair_to_words.pop(pair, None)
            merged_updates[_merge_word(old_word, best_pair, new_token_id)] += freq

        for new_word, freq in merged_updates.items():
            word_freqs[new_word] += freq
            for pair, count in _word_pair_counts(new_word).items():
                pair_freqs[pair] += count * freq
                pair_to_words[pair].add(new_word)

    vocab = {token_id: token for token_id, token in enumerate(token_bytes)}
    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("utf-8")
    return vocab, merges


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.special_tokens = special_tokens or []
        special_token_bytes = {token.encode("utf-8") for token in self.special_tokens}
        mergeable_ranks = {
            token_bytes: token_id
            for token_id, token_bytes in vocab.items()
            if token_bytes not in special_token_bytes
        }
        special_token_map = {
            special_token: token_id
            for token_id, token_bytes in vocab.items()
            for special_token in self.special_tokens
            if token_bytes == special_token.encode("utf-8")
        }
        self.special_token_map = special_token_map
        self.encoding = tiktoken.Encoding(
            name="cs336_bpe",
            pat_str=GPT2_PATTERN,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_token_map,
            explicit_n_vocab=len(vocab),
        )
        if self.special_tokens:
            special_pattern = "|".join(regex.escape(token) for token in sorted(self.special_tokens, key=len, reverse=True))
            self._special_regex = regex.compile(special_pattern)
        else:
            self._special_regex = None

    def encode(self, text: str) -> list[int]:
        if self._special_regex is None:
            return self.encoding.encode_ordinary(text)

        token_ids: list[int] = []
        last_end = 0
        for match in self._special_regex.finditer(text):
            if match.start() > last_end:
                token_ids.extend(self.encoding.encode_ordinary(text[last_end : match.start()]))
            token_ids.append(self.special_token_map[match.group(0)])
            last_end = match.end()
        if last_end < len(text):
            token_ids.extend(self.encoding.encode_ordinary(text[last_end:]))
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        return self.encoding.decode(token_ids)

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        yield from self.encode("".join(iterable))


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> BPETokenizer:
    return BPETokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)
