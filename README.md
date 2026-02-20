# ⚡ BoltRoute

**High-speed, local-first model orchestration for Apple Silicon.**

BoltRoute is a lightweight framework designed to bridge the gap between "Tiny" and "Powerful" Language Models. It uses a lightning-fast **Intent Classifier** (0.5B parameters) to triage user queries and dynamically swap in specialized **Expert Models** (1B–3B parameters) in real-time using Apple's Unified Memory.

Built specifically for the **MLX** ecosystem, BoltRoute allows you to run complex agentic workflows on a base MacBook (16GB RAM) with **zero API costs** and **total privacy**.

---

## 🚀 The Problem
Using a 70B model to classify a sentiment or format a JSON string is inefficient. Conversely, using a 1B model for everything often leads to poor results. 

**BoltRoute** solves this by treating your local LLMs as a "Mixture of Experts":
1. **The Router:** A tiny, "always-on" model that identifies the user's intent.
2. **The Experts:** Domain-specific models (Coding, Math, Creative) that are loaded only when needed.

---

## ✨ Features
* **Sub-100ms Routing:** Optimized for the M4 Neural Engine to ensure the triage phase is imperceptible.
* **Dynamic Expert Swapping:** Efficiently manages VRAM by loading/unloading models using MLX's memory mapping.
* **Privacy by Default:** 100% local. No data ever leaves your machine.
* **Hardware Optimized:** Specifically tuned for Apple Silicon Unified Memory architectures.

---

## 📊 Benchmarks (M4 MacBook, 16GB RAM)
| Setup | Task | Latency | Accuracy (Niche) |
| :--- | :--- | :--- | :--- |
| **Llama-3-8B (Base)** | SQL Generation | NA | NA |
| **BoltRoute (Expert)** | **SQL Generation** | NA| NA |

*Note: BoltRoute test conducted using a 0.5B Router + Qwen2.5-Coder-1.5B Expert.*

---

## 🛠️ Installation

```bash
# Clone the repo
git clone [https://github.com/your-username/BoltRoute.git](https://github.com/your-username/BoltRoute.git)
cd BoltRoute

# Install dependencies
pip install mlx-lm
