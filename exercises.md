# Exercises

Things to try, roughly in order of difficulty. Each one is designed to deepen one specific concept from the lecture.

## 🟢 Easy — get a feel for the knobs

1. **Temperature sweep.** Run `generate.py` with `--temperature 0.1`, `0.5`, `1.0`, `1.5`. What happens to the output? Why does T=0.1 produce repetitive text while T=1.5 produces garbage? Map this to the softmax formula.

2. **Top-k sweep.** Same exercise with `--top_k 1`, `5`, `40`, `200`. What's the difference between low T + high top_k versus high T + low top_k?

3. **Vary `block_size`.** In `model.py`, change `block_size` from 128 to 32. Retrain. Now try 256. What does this affect, and what's the cost? (Hint: attention is O(n²).)

4. **Vary depth and width.** Try `n_layer=2, n_embd=64` versus `n_layer=8, n_embd=256`. How does parameter count change? How does loss change?

## 🟡 Medium — touch the architecture

5. **Print attention weights.** Modify `MultiHeadSelfAttention.forward` to optionally return the `att` tensor before it gets multiplied by V. For a trained model, feed in a sentence and visualize the attention pattern for one head (e.g. with `matplotlib.imshow`). Does the model attend to where you'd expect?

6. **Remove positional embeddings.** Comment out `+ self.pos_emb(pos)` in `MiniGPT.forward`. Retrain. The loss should plateau much higher. Why? (Hint: without positions, the transformer becomes permutation-invariant — `"the cat sat"` and `"sat the cat"` look identical.)

7. **Remove the causal mask.** Delete the `masked_fill` line. Retrain on the language modeling objective. Loss will collapse to ~0. Why is this bad? (Hint: the model can now see the answer.)

8. **Remove residual connections.** Change `x = x + self.attn(self.ln1(x))` to `x = self.attn(self.ln1(x))`. Train with `n_layer=8`. The model will fail to learn. Why? (Hint: gradients have to traverse 8 nonlinearities with nothing to flow around them.)

9. **Single-head vs multi-head.** Compare `n_head=1` against `n_head=8` keeping `n_embd` fixed. Is there a difference at this scale?

## 🔴 Harder — extend the model

10. **Switch to BPE tokenization.** Use HuggingFace's `tokenizers` or `tiktoken` library. You'll get much better sample-efficiency: each token carries roughly 4 characters of information instead of 1.

11. **Add a KV cache.** Right now `generate()` re-encodes the entire context every step (O(n²) per token). Cache the K and V tensors per layer so each step costs O(n). This is what production inference servers do.

12. **Swap learned positional embeddings for sinusoidal.** Implement the cos/sin formula from the original paper. Compare loss curves.

13. **Implement rotary positional embeddings (RoPE).** Modern models (LLaMA, Mistral, GPT-4) use this. It's applied to Q and K inside the attention layer rather than added to embeddings.

14. **Fine-tune on different text.** Replace `data/sample.txt` with anything — your own writing, code, lyrics, JSON, Python source. The same code works on any text. What kinds of structure does it pick up?

15. **Use `torch.nn.functional.scaled_dot_product_attention`.** Replace the manual attention computation with PyTorch's fused implementation. Measure the speedup. (On GPU, expect 3-10x faster.)

## 🟣 If you really want to go deep

16. **Build the encoder side.** Add an encoder block (same as decoder, but no causal mask, plus cross-attention from decoder to encoder). Now you have a translation-style transformer like T5.

17. **Train a small BERT.** Same code, but: remove the causal mask, randomly mask out 15% of input tokens, and predict the masked tokens (instead of next-token prediction).

18. **Mixture of Experts.** Replace the `FeedForward` module with a sparse MoE — a router that picks 2 of 8 FFNs to route each token through. This is how Mixtral, DeepSeek, and GPT-4 are believed to scale.

19. **Measure scaling laws.** Train models at 5 different sizes (~100K, 300K, 1M, 3M, 10M params). Plot loss vs parameter count on a log-log scale. You should see a roughly straight line — those are Chinchilla-style scaling laws in miniature.

## Stretch — a tiny language the model can actually run

Python and C are too big for this MiniGPT: programs do not fit in 128 characters, and one missing colon or brace makes the file junk. The stretch uses a Logo-style turtle dialect instead. Same model (`model.py`), same training loop, different text. The interpreter is Python's stdlib `turtle`.

Draw a known-good program first so you know the artist works:

```bash
python turtle_lang.py --run data/turtle_sample.txt
```

20. **Train the turtle model.** Run `python train_turtle.py`. It writes `data/turtle.txt` if needed, trains for 3000 steps, and saves a sample to `checkpoints/turtle_sample.txt`. Draw it with `python turtle_lang.py --run checkpoints/turtle_sample.txt`. Did you get a square, a polygon, or a scribble? Did `parse()` accept it?

21. **Temperature vs run rate.** Using `checkpoints/turtle_gpt.pt`, sample 10 programs at `--temperature 0.2`, `0.5`, and `1.0` (keep `--top_k 10`). Paste each into `parse()` (or save a file and `--run` it). How often is the sample a valid program? Why does low T win here when Shakespeare wanted more variety?

22. **Add a command.** Teach the dialect `circle N` (map it to `turtle.circle`). Extend `tokenize` / `parse` / `execute`, add it to `make_program`, retrain. This is the whole compiler pipeline in miniature: grammar, interpreter, data, model.

23. **Loss is the wrong score.** Compare the Shakespeare loss curve (`train.py`) to the turtle one (`train_turtle.py`). Turtle should drop faster — the language is tiny. Then generate a sample with val loss still around 1.x that nevertheless draws. The metric that matters is "the turtle moved," not a number near 0.2.

## Stretch 2 — a phrasebook, not ChatGPT

Stretch 1 continues turtle. Stretch 2 maps a **closed list of English captions** onto those programs. Same model, eight templates per shape (`draw a …`, `sketch a …`, `make a …`, …). `box` and `square` share a builder.

```bash
python turtle_lang.py --run data/turtle2_sample.txt
python train_turtle2.py
```

24. **Prompt by name.** After training, run `generate.py` with `--checkpoint checkpoints/turtle2_gpt.pt --temperature 0.2 --top_k 10` and prompt `draw a square` (end with a newline). Does `parse()` accept it? Does `--run` look like a square? Try `sketch a box` (same drawing, different caption).

25. **The eight paraphrases.** Using `captions_for("house")` in `turtle2_corpus.py` as the list, try all eight house prompts. How many produce a valid program? Try `draw a castle`. Why does that fail when `draw a house` works?

26. **Add a shape.** Write a builder in `turtle_shapes.py` (keep it under `MAX_BODY_CHARS`), register it in `SHAPES`, regenerate `data/turtle2.txt`, retrain. You should not have to touch `turtle_lang.py`. That is the open/closed split: grammar stays put, drawings extend.

27. **Caption vs code.** Sample stretch 1 with prompt `draw a square` and stretch 2 with prompt `repeat 4`. Crossed prompts should be worse than in-distribution ones. The weights did not "learn English"; they learned which characters follow which characters in *that* file.

## Stretch 3 — capacity, context, and steps

Same captions and dialect as stretch 2; a larger MiniGPT (~5M params, 256 context, 10000 steps). Scale is only in `train_turtle3.py` — `model.py` defaults stay the small teaching toy.

```bash
python train_turtle3.py
```

Expect about an hour on CPU. On GPU it is much faster.

28. **Stretch 2 vs stretch 3.** After both are trained, try the same five prompts on each checkpoint (`draw a square`, `sketch a box`, `draw a triangle`, `draw a flower`, `draw a house`) at temperature `0.2`. How often does each parse? How often is the *right* shape? Where does the bigger model help most?

29. **Time the run.** Note wall time for `train_turtle3.py` on your machine. If it is ~30 minutes, raise `MAX_ITERS`. If it is past 90 minutes or the machine swaps, try `N_EMBD = 192`, `N_HEAD = 6`, or `BATCH_SIZE = 8`. What is the trade-off?

30. **Defaults stay small.** Confirm `Config` in `model.py` is still `n_layer=4`, `n_embd=128`. Why keep stretch 1/2 on the tiny defaults while stretch 3 overrides in the trainer? (Hint: open/closed — demos extend without rewriting the core.)

---

Send back results of any of these if you want to compare notes.
