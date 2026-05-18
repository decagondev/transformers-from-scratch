"""
Download the full Tiny Shakespeare corpus (~1MB).

Run once before training for better results:
    python download_data.py

The repo ships with a small sample (data/sample.txt, ~15KB) so you can
train immediately, but the full corpus produces much more interesting output.
"""

import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEST = "data/tinyshakespeare.txt"

os.makedirs("data", exist_ok=True)

print(f"Downloading {URL}\n  -> {DEST}")
urllib.request.urlretrieve(URL, DEST)

size = os.path.getsize(DEST)
print(f"Done. Wrote {size:,} bytes.")
print("\nNow run:  python train.py")
