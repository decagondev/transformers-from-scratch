"""
Load a trained checkpoint and generate text from a prompt.

Run:
    python generate.py
    python generate.py --prompt "ROMEO:" --max_new_tokens 500 --temperature 0.8
"""

import argparse
import torch
from model import MiniGPT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/mini_gpt.pt")
    parser.add_argument("--prompt", default="\n",
                        help="Starting text. The model continues from here.")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.9,
                        help="Lower = more deterministic, higher = more random.")
    parser.add_argument("--top_k", type=int, default=40,
                        help="Sample from the top-k tokens only.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    cfg = ckpt["config"]
    stoi = ckpt["stoi"]
    itos = ckpt["itos"]

    model = MiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda ids: "".join(itos[i] for i in ids)

    ids = encode(args.prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(decode(out[0].tolist()))


if __name__ == "__main__":
    main()
