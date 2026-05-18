# Transformer from Scratch

A minimal, heavily-commented decoder-only Transformer (GPT-style), built to mirror the lecture and give you something concrete to play with.

You can read every line of the model in about 15 minutes. Train it on a laptop CPU in a couple of minutes. Watch loss go down and Shakespeare emerge.

```
.
├── model.py            # the architecture - read this first
├── train.py            # training loop
├── generate.py         # sample from a trained checkpoint
├── download_data.py    # fetch the full ~1MB Tiny Shakespeare corpus
├── data/
│   └── sample.txt      # small bundled corpus (~15KB), enough to run immediately
├── exercises.md        # things to try after you've got it running
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Only dependency is PyTorch.

## Run it

```bash
# (Optional but recommended) get the full ~1MB corpus
python download_data.py

# Train
python train.py

# Sample from the trained model
python generate.py --prompt "ROMEO:" --max_new_tokens 500
```

Training prints loss every 300 steps. After ~3000 steps on the full corpus you should see lines like:

```
ROMEO:
But that I shall give the night the bear:
I will not take my sister to the world.
```

It's still gibberish if you read closely, but it's *learned-the-format* gibberish. The model has figured out character names go in caps with a colon, lines are roughly iambic, blocks are separated by blank lines. That's it doing pattern extraction from raw characters.

## How it maps to the lecture

| Slide concept            | Where to find it in code                                    |
|--------------------------|-------------------------------------------------------------|
| Tokens → embeddings      | `MiniGPT.__init__` (`tok_emb`, `pos_emb`)                   |
| Q, K, V projection       | `MultiHeadSelfAttention.qkv`                                |
| Scaled dot-product       | `att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)`|
| Causal mask              | `att.masked_fill(self.mask[...] == 0, float("-inf"))`       |
| Softmax over scores      | `F.softmax(att, dim=-1)`                                    |
| Multi-head split + merge | the `.view(B, T, n_head, head_dim).transpose(1, 2)` dance   |
| Feed-forward block       | `FeedForward` class                                         |
| Residual + LayerNorm     | `Block.forward`                                             |
| Stacked transformer blocks | `MiniGPT.blocks` list                                     |
| Next-token prediction loss | `F.cross_entropy(...)` in `MiniGPT.forward`               |
| Autoregressive sampling  | `MiniGPT.generate`                                          |

## What this is NOT

This is a teaching toy. To keep things short and readable, we skipped:

- **BPE tokenization** — we use raw characters. Real LLMs use byte-pair encoding (~50K-100K vocab) which is much more compute-efficient.
- **Flash attention / fused kernels** — we use plain PyTorch ops. Real models use [FlashAttention](https://github.com/Dao-AILab/flash-attention) or `torch.nn.functional.scaled_dot_product_attention` for 5-10x speedups.
- **KV cache for inference** — `generate()` recomputes everything every step. Real systems cache K and V.
- **Mixed precision, gradient accumulation, distributed training** — all the things you need to actually scale.
- **Rotary positional embeddings (RoPE)** — we use simple learned positional embeddings; modern models almost all use RoPE.
- **Encoder-decoder variants** — this is decoder-only (like GPT). BERT-style encoder-only and T5-style encoder-decoder are easy modifications.

Once you understand this, those are all bolt-ons. The core architecture in `model.py` is the same one that runs at every scale.

## Hardware notes

- **CPU only**: defaults train in ~3-5 minutes. You'll get coherent character-level output.
- **GPU**: drops to ~30 seconds. Try bumping `n_layer`, `n_head`, `n_embd` and `block_size` in `model.py` for a noticeably better model.

## Where to go next

- Read [exercises.md](exercises.md) for guided things to try
- [Andrej Karpathy's "Let's build GPT" video](https://www.youtube.com/watch?v=kCc8FmEb1nY) covers the same architecture in much more depth
- [nanoGPT](https://github.com/karpathy/nanoGPT) — same idea, production-quality, trains GPT-2 reproductions
- [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/) — the original encoder-decoder paper, annotated with PyTorch
- [Attention is All You Need](https://arxiv.org/abs/1706.03762) — the 2017 paper that started it all
