# 🧠 Pisto GPT — Transformer / LLM from Scratch

This project is a **Transformer-based Language Model (LLM)** built completely from scratch using **NumPy**, without deep learning frameworks like PyTorch or TensorFlow.

It is designed for **educational purposes**, to deeply understand how modern LLMs (like GPT) work internally.

---

# 🚀 Features

- ⚙️ Transformer architecture implemented from scratch
- 🧠 Self-Attention mechanism (Q, K, V)
- 🔁 Multi-layer decoder-style model
- 📊 MLP (Feed Forward Network)
- 🔤 Custom tokenizer integration
- 💾 Save / Load model weights (`.npz`)
- 🎲 Sampling-based text generation:
  - Temperature scaling
  - Top-k sampling
  - Softmax probability distribution

---

# 🏗️ Model Architecture

The model consists of:

- Embedding layer
- N Transformer blocks:
  - Self-Attention
  - MLP (Feed Forward)
- Output projection layer

Total parameters: ~30M (varies depending on configuration)

---

# 📦 Requirements

```bash
numpy