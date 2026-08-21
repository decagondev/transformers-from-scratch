"""
Train MiniGPT on labeled turtle programs (caption then code).

Stretch 1 taught the model to continue turtle. This stretch teaches a closed
phrasebook: ``draw a square`` continues as a square program. Same MiniGPT,
same loop, different text.

Run:
    python train_turtle2.py

Then draw a sample:
    python turtle_lang.py --run checkpoints/turtle2_sample.txt

Or prompt with a caption:
    python generate.py --checkpoint checkpoints/turtle2_gpt.pt --prompt "draw a square
" --temperature 0.2 --top_k 10
"""

import os
import time
import torch
from model import MiniGPT, Config
from turtle2_corpus import write_corpus
from turtle_lang import ParseError, first_program, parse

# -----------------------------
# Hyperparameters - tweak these
# -----------------------------
DATA_PATH = "data/turtle2.txt"
CHECKPOINT_PATH = "checkpoints/turtle2_gpt.pt"
SAMPLE_PATH = "checkpoints/turtle2_sample.txt"
SAMPLE_PROMPT = "draw a square\n"
BATCH_SIZE = 32
MAX_ITERS = 3000
EVAL_INTERVAL = 300
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_ITERS = 50
SEED = 1337
N_PROGRAMS = 4000
# -----------------------------

if not os.path.exists(DATA_PATH):
    write_corpus(DATA_PATH, n_programs=N_PROGRAMS, seed=SEED)

torch.manual_seed(SEED)

# 1. Load data and build a character-level tokenizer.
with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(f"Loaded {len(text):,} characters, vocab size = {vocab_size}")

# 2. Train/val split (90/10)
data = torch.tensor(encode(text), dtype=torch.long)
split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]

# 3. Same MiniGPT as Shakespeare / turtle stretch 1
cfg = Config(vocab_size=vocab_size)
model = MiniGPT(cfg).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model has {n_params / 1e6:.2f}M parameters")


def get_batch(split):
    """Sample BATCH_SIZE random windows of length block_size from the data."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.block_size, (BATCH_SIZE,))
    x = torch.stack([d[i : i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss():
    """Average loss over a handful of batches (less noisy than a single batch)."""
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# 4. Training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
start = time.time()

for it in range(MAX_ITERS + 1):
    if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
        losses = estimate_loss()
        elapsed = time.time() - start
        print(
            f"step {it:5d} | train loss {losses['train']:.4f} "
            f"| val loss {losses['val']:.4f} | {elapsed:.1f}s elapsed"
        )

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# 5. Save checkpoint + tokenizer
os.makedirs("checkpoints", exist_ok=True)
torch.save(
    {
        "model_state": model.state_dict(),
        "config": cfg,
        "stoi": stoi,
        "itos": itos,
    },
    CHECKPOINT_PATH,
)
print(f"\nSaved checkpoint to {CHECKPOINT_PATH}")

# 6. Continue from a caption and check the program parses
print("\n=== Sample after training ===")
prompt_ids = encode(SAMPLE_PROMPT)
idx = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
generated = model.generate(idx, max_new_tokens=120, temperature=0.2, top_k=10)
sample = first_program(decode(generated[0].tolist()))
print(sample)

os.makedirs(os.path.dirname(SAMPLE_PATH), exist_ok=True)
with open(SAMPLE_PATH, "w", encoding="utf-8") as f:
    f.write(sample)
    f.write("\n")

try:
    parse(sample)
    print(f"\nSample parsed. Draw it with:\n    python turtle_lang.py --run {SAMPLE_PATH}")
except ParseError as exc:
    print(f"\nSample did not parse ({exc}). Try generate.py with --temperature 0.2")
