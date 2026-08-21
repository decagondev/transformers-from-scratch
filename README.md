# Transformer from Scratch

A minimal, heavily-commented decoder-only Transformer (GPT-style), built to mirror the lecture and give you something concrete to play with.

You can read every line of the model in about 15 minutes. Train it on a laptop CPU in a couple of minutes. Watch loss go down and Shakespeare emerge.

```
.
├── model.py            # the architecture - read this first
├── train.py            # training loop (Shakespeare)
├── generate.py         # sample from a trained checkpoint
├── download_data.py    # fetch the full ~1MB Tiny Shakespeare corpus
├── turtle_lang.py      # tiny Logo dialect + stdlib turtle runner (stretch)
├── train_turtle.py     # same MiniGPT, trained on turtle programs (stretch 1)
├── turtle_shapes.py    # named drawings: square, house, flower, ... (stretch 2)
├── turtle2_corpus.py   # English caption + program pairs (stretch 2)
├── train_turtle2.py    # same MiniGPT, trained on labeled turtle (stretch 2)
├── test_turtle_lang.py
├── test_turtle_shapes.py
├── test_turtle2_corpus.py
├── data/
│   ├── sample.txt             # small bundled Shakespeare sample so train.py always runs
│   ├── turtle_sample.txt      # one known-good turtle program; draw with --run
│   └── turtle2_sample.txt     # labeled square: "draw a square" then the program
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

## Stretch: a turtle that actually runs

Shakespeare is the right first demo, but the samples will not "run" in any interpreter. The stretch path trains the **same MiniGPT** on a tiny Logo dialect whose programs fit in the 128-character context window. Every training example is valid by construction, so a successful sample is something you can draw.

```
repeat 4 [ fd 50 rt 90 ]
end
```

```bash
# Optional: peek at a known-good program (stdlib turtle; click the window to close)
python turtle_lang.py --run data/turtle_sample.txt

# Train (writes data/turtle.txt if missing, a couple of minutes on CPU)
python train_turtle.py

# Draw the sample saved at the end of training
python turtle_lang.py --run checkpoints/turtle_sample.txt

# More samples from the checkpoint
python generate.py --checkpoint checkpoints/turtle_gpt.pt --prompt "repeat 4" --temperature 0.2 --top_k 10
```

The dialect lives in `turtle_lang.py`: `fd` / `bk` / `rt` / `lt` / `pu` / `pd` / `repeat N [ ... ]` / `end`. The artist is Python's built-in [`turtle`](https://docs.python.org/3/library/turtle.html) module (Tk). No extra pip dependency. Drawing needs a display; the parser and tests do not.

Judge this one by **run rate** (does `parse()` accept the sample?), not by pushing loss toward 0. Sample at low temperature (`0.2`–`0.3`). Details and follow-ups are in [exercises.md](exercises.md).

## Stretch 2: ask for a drawing by name

Stretch 1 continues turtle code (`repeat 4` → a square). It will not follow `"draw a square"` — that English was never in the training file. Stretch 2 trains the **same MiniGPT** on labeled pairs: eight captions per shape, then the program.

```
draw a square
repeat 4 [ fd 50 rt 90 ]
end
```

`box` uses the same recipe as `square`. Other names: triangle, rectangle, pentagon, hexagon, octagon, star, circle, diamond, flower, house. This is a closed phrasebook, not ChatGPT. `"draw a castle"` was never seen and will fail.

```bash
# Known-good labeled program (stdlib turtle; click the window to close)
python turtle_lang.py --run data/turtle2_sample.txt

# Train (writes data/turtle2.txt if missing)
python train_turtle2.py

# Draw the sample saved at the end of training
python turtle_lang.py --run checkpoints/turtle2_sample.txt

# Prompt with a caption (note the newline after the phrase)
python generate.py --checkpoint checkpoints/turtle2_gpt.pt --prompt "sketch a box
" --temperature 0.2 --top_k 10
```

The caption is ignored by `parse()`; only the turtle lines run. Sample at `0.2`. Exercises 24–27 cover the eight paraphrases and adding a shape.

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

- Draw a square with stretch 1, then try `draw a square` with stretch 2 (above). Read [exercises.md](exercises.md) for guided things to try
- [Andrej Karpathy's "Let's build GPT" video](https://www.youtube.com/watch?v=kCc8FmEb1nY) covers the same architecture in much more depth
- [nanoGPT](https://github.com/karpathy/nanoGPT) — same idea, production-quality, trains GPT-2 reproductions
- [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/) — the original encoder-decoder paper, annotated with PyTorch
- [Attention is All You Need](https://arxiv.org/abs/1706.03762) — the 2017 paper that started it all
