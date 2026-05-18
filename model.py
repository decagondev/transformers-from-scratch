"""
A minimal decoder-only Transformer (GPT-style), built from first principles.

The full forward pass goes:
  tokens -> token + positional embeddings
         -> N x [ MaskedSelfAttention -> FeedForward ] with residuals + LayerNorm
         -> final LayerNorm -> linear projection back to vocab logits

Everything below maps directly to the lecture slides. Read top to bottom.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class Config:
    vocab_size: int = 65       # set at train time once we know the data
    block_size: int = 128      # max context length (how far attention can look back)
    n_layer: int = 4           # number of transformer blocks stacked
    n_head: int = 4            # number of attention heads
    n_embd: int = 128          # embedding dim (must be divisible by n_head)
    dropout: float = 0.1


# ---------------------------------------------------------------------------
# 1. Self-attention: the core operation
# ---------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """
    For each token, build a Query, Key, Value vector. The Query is "what am I
    looking for?", the Key is "what do I offer?", the Value is "what I'll
    contribute if you pick me". Attention weights = softmax(Q @ K^T / sqrt(d)).
    Output = weighted sum of Values.

    We do this in parallel across `n_head` heads (each on a slice of the
    embedding dim), then concatenate. The causal mask prevents a token from
    attending to future tokens during training.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # One big linear for Q, K, V (cheaper than three separate ones)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Causal mask: lower-triangular matrix of 1s.
        # Registered as a buffer so it moves with .to(device) but isn't a parameter.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape  # batch, time (sequence length), channels (embed dim)

        # Project to Q, K, V and split into heads.
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, h, T, d)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, h, T, T)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask: set future positions to -inf so softmax kills them.
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Weighted sum of values, then merge heads back together.
        y = att @ v                                  # (B, h, T, d)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


# ---------------------------------------------------------------------------
# 2. Feed-forward network (applied position-wise)
# ---------------------------------------------------------------------------
class FeedForward(nn.Module):
    """
    A simple 2-layer MLP applied to every position independently.
    Expands to 4x the embed dim by convention, then projects back.
    This is where most of the model's parameters actually live.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# 3. Transformer block: attention + FFN, each wrapped in residual + LayerNorm
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """
    Pre-norm formulation (LayerNorm BEFORE the sublayer). Pre-norm is more
    stable to train than the post-norm in the original 2017 paper.

        x = x + Attention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = MultiHeadSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# 4. The full model
# ---------------------------------------------------------------------------
class MiniGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # Token embedding: each vocab id -> learned vector of size n_embd
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)

        # Positional embedding: each position 0..block_size-1 -> learned vector
        # (We use learned positional embeddings here for simplicity. Sinusoidal
        # and rotary alternatives are discussed in the slides.)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)

        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Tie input and output embeddings (parameter saving; common in GPT-style)
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"

        # Build input representation: token embedding + positional embedding
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)  # (1, T)
        x = self.tok_emb(idx) + self.pos_emb(pos)                 # (B, T, n_embd)
        x = self.drop(x)

        # Run through stacked transformer blocks
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        # Project back to vocabulary logits at every position
        logits = self.head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy over the flattened (B*T, vocab) predictions
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressive sampling. Feed in a prompt `idx` of shape (B, T) and
        keep appending one token at a time until max_new_tokens is reached.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens (positional embeddings only
            # know about positions 0..block_size-1).
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # only need the last position

            if top_k is not None:
                # Keep only the k most likely tokens, set the rest to -inf
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx
