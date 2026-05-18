"""
Train MiniGPT on a small text file (default: data/tinyshakespeare.txt).

This is a *character-level* model: the "vocabulary" is just the set of unique
characters in the file. That keeps tokenization trivial so you can focus on the
transformer itself. In a real GPT, you'd use byte-pair encoding (BPE).

Run:
    python train.py

Tweak hyperparameters in CONFIG below. With the defaults this trains in a
couple of minutes on CPU and produces recognizable (if nonsensical) Shakespeare.
"""

import os
import time
import torch
from model import MiniGPT, Config

# -----------------------------
# Hyperparameters - tweak these
# -----------------------------
# Default to the full corpus if it's been downloaded (see download_data.py),
# otherwise use the small bundled sample so the script always runs.
DATA_PATH = (
    "data/tinyshakespeare.txt"
    if os.path.exists("data/tinyshakespeare.txt")
    else "data/sample.txt"
)
BATCH_SIZE = 32
MAX_ITERS = 3000
EVAL_INTERVAL = 300
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EVAL_ITERS = 100
SEED = 1337
# -----------------------------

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

# 3. Build the model
cfg = Config(vocab_size=vocab_size)
model = MiniGPT(cfg).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model has {n_params/1e6:.2f}M parameters")


def get_batch(split):
    """Sample BATCH_SIZE random windows of length block_size from the data."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - cfg.block_size, (BATCH_SIZE,))
    x = torch.stack([d[i:i + cfg.block_size] for i in ix])
    y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])  # shifted by 1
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
    "checkpoints/mini_gpt.pt",
)
print("\nSaved checkpoint to checkpoints/mini_gpt.pt")

# 6. Generate a quick sample so you can see it working
print("\n=== Sample after training ===")
context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
generated = model.generate(context, max_new_tokens=400, temperature=1.0, top_k=40)
print(decode(generated[0].tolist()))
