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

---

Send back results of any of these if you want to compare notes.
