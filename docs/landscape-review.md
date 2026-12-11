# Technical Landscape Review: Rust & Systems LLM Inference Engines

## 1. Purpose

Before designing Project Mnemosyne, we reviewed the existing Rust ML/LLM
inference ecosystem alongside key C++, Python, and academic reference systems.
This review establishes:
1. Where existing engines overlap with our goals.
2. What licenses apply to reference projects.
3. Where genuine differentiation and research gaps exist for **16 GB commodity
   hardware (Apple M4 unified memory + x86-64 CPU-only)** under strict memory
   budgets.

We explicitly do **not** claim novelty for individual techniques (e.g., PagedAttention,
KIVI quantization, SnapKV eviction, FlashAttention, or FlexLLMGen offloading).
Each technique originates in prior published work; Mnemosyne's contribution is
their **cohesive, observable, Rust-native unification under a closed-loop memory
budget controller** on consumer hardware.

---

## 2. Rust ML & LLM Inference Ecosystem

| Project | Role & Architecture | Backends | Model Formats | Memory / KV Features | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`huggingface/candle`** | Minimalist PyTorch-like Rust tensor library | CPU (MKL/Accelerate/SIMD), CUDA, Metal, WASM | Safetensors, GGUF | Zero-copy `mmap`; basic contiguous KV caches in model examples | Apache-2.0 / MIT |
| **`EricLBuehler/mistral.rs`** | Production LLM serving engine built atop `candle` | CPU, CUDA, Metal | GGUF, Safetensors, ISQ | PagedAttention, continuous batching, speculative decoding, prefix cache | MIT |
| **`tracel-ai/burn`** | Full deep-learning framework (training + inference) with CubeCL | WGPU, CUDA, Candle, NdArray, LibTorch | Safetensors, Burn | Graph/backend abstractions; training-first rather than KV-budgeted serving | Apache-2.0 / MIT |
| **`sonos/tract`** | Pure-Rust embedded neural net runtime (`no_std` friendly) | CPU (hand-tuned SIMD) | ONNX, TFLite | Static graph arena; not designed for dynamic autoregressive LLM KV policies | Apache-2.0 / MIT |
| **`pykeio/ort`** | Safe Rust bindings to Microsoft C++ ONNX Runtime | CPU, CUDA, TensorRT, DirectML, OpenVINO | ONNX | Delegates execution & memory to C++ ORT; opaque internals for custom research | Apache-2.0 / MIT |
| **`huggingface/ratchet`** | WebGPU-first cross-platform ML inference in Rust | WGPU, CPU | GGUF / custom | Compact shader-driven inference; focused on browser/WGPU portability | Apache-2.0 |
| **`floneum/kalosm`** | Local AI app/agent framework wrapping `candle` / `llama.cpp` | CPU, Metal, CUDA | GGUF | Application-level abstractions (structured generation, RAG), not low-level runtime research | MIT / Apache-2.0 |
| **`utilityai/llama-cpp-2` (etc.)** | FFI bindings to C++ `llama.cpp` | `llama.cpp` backends | GGUF | Exposes `ggml` allocations & KV cache across FFI boundary | MIT |
| **`yusiwen/minfer` (`llm-inference-book`)** | Educational from-scratch Rust LLM engine & companion book | CPU (scalar, AVX2, NEON), CUDA | GGUF | Clean pedagogical walkthrough of GGUF -> kernels -> CUDA; lacks Metal & adaptive KV | Apache-2.0 / MIT (verify per repo) |

---

## 3. Cross-Language Systems & Research References

| Reference Project | Core Contribution Studied | Primary Target Hardware | Key Limitation for Mnemosyne's Niche | License |
| :--- | :--- | :--- | :--- | :--- |
| **`ggml-org/llama.cpp`** | Ubiquitous C/C++ inference engine, GGUF format, K-quants, Metal/AVX2/NEON kernels | Consumer CPUs, Apple Silicon, GPUs | Static KV allocation & user-chosen static quantization; no unified closed-loop adaptive budget controller | MIT |
| **`ml-explore/mlx`** | Apple Silicon array framework with lazy evaluation & unified memory zero-copy | Apple Silicon (Metal/CPU) | macOS/Apple Silicon-only; does not run Metal path or identical runtime on Windows x86-64 | MIT |
| **`vllm-project/vllm`** | PagedAttention, continuous batching, chunked prefill | Datacenter NVIDIA/AMD GPUs (Python + C++/CUDA) | Assumes multi-GPU / large HBM servers and Python orchestration | Apache-2.0 |
| **`sgl-project/mini-sglang`** | ~5k-line educational Python prototype of RadixAttention, chunked prefill, PagedAttention | Datacenter CUDA GPUs | Python + CUDA focus; not Rust, CPU, or Apple Metal | Apache-2.0 |
| **`jy-yuan/KIVI`** | Asymmetric 2-bit/4-bit KV quantization (per-channel Keys, per-token Values + residual buffer) | CUDA / PyTorch | Research prototype in Python/Triton/CUDA; not integrated into a budget-aware Rust engine | MIT |
| **`FasterDecoding/SnapKV`** | Prompt-window attention clustering & pooling to evict low-importance KV tokens | CUDA / PyTorch | Static per-request budget hyperparameter; paired here with AdaKV/PyramidKV literature insights | MIT |
| **`microsoft/MInference`** | Dynamic sparse prefill attention patterns (A-shape, vertical-slash, block-sparse) | CUDA / Triton | Targets million-token datacenter prefill; informs sparse attention cost models | MIT |
| **`FMInference/FlexLLMGen`** | Linear-programming offloading across GPU/CPU/Disk under memory limits | Single-GPU + Host RAM + NVMe | Throughput-oriented batch offline generation in Python; high latency for interactive decode | Apache-2.0 |

*(Note: Literature follow-ups such as **AdaKV** and **PyramidKV** further demonstrate
that uniform budgets across heads/layers underperform head-wise and layer-wise
adaptive KV budgeting.)*

---

## 4. Overlap Analysis & Meaningful Differentiation

### Where Mnemosyne Intentionally Overlaps (Standard Building Blocks)
- Strided `Tensor` / `Layout` metadata, `Safetensors` & `GGUF` loading, `BPE` tokenization, Llama/Qwen decoder blocks, `Q4`/`Q8` weight quantization, Paged KV blocks, and OpenAI SSE endpoints are well-established engineering building blocks. We implement them from scratch in Rust both for pedagogical mastery and for full control over memory accounting.

### Mnemosyne's 4 Differentiation Pillars
1. **Closed-Loop Memory Budget as a First-Class Runtime Invariant:**
   Unlike `candle` or `minfer` (where memory is allocated opportunistically) or `vLLM` (built around 24–80 GB datacenter HBM pools), Mnemosyne tracks every byte in `MemoryLedger` from Phase 0 (`Weights`, `KvCache`, `Activations`, `Scratch`) and enforces hard RAM ceilings suited to **16 GB consumer machines**.
2. **Joint Policy Adaptation Across Subsystems (Phase 12):**
   Most research prototypes optimize one axis in isolation (only KIVI, or only SnapKV, or only offloading). Mnemosyne's planned Phase 12 controller treats **KV precision (FP16 vs KIVI 4/2-bit)**, **KV eviction (SnapKV/layer-wise budget)**, **attention tiling (FlashAttention block size)**, **buffer reuse**, and **CPU vs Metal placement** as coupled knobs inside a single memory-bandwidth-quality budget.
3. **True Dual-Platform Parity (Apple Silicon Unified Memory + x86-64 CPU-Only):**
   `mlx` excels on Apple Silicon but leaves x86-64 Windows behind; `minfer` targets x86-64/CUDA without Metal. Mnemosyne guarantees an identical Rust tensor/numerical contract across Mac mini M4 (ARM64 + Metal) and Intel Core i5 (x86-64 AVX2/FMA) from the same repository.
4. **Built-In Correctness Oracle & Pedagogical Observability:**
   Every kernel follows a strict 3-tier verification chain (`PyTorch -> Rust Scalar -> Rust SIMD/Metal`) and pairs implementation with formal math/roofline documentation (`docs/learning/`) and live telemetry (Phase 17).

---

## 5. License Respect & Clean-Room Policy

- All external projects above are studied conceptually and for format specifications (e.g., GGUF binary spec, Safetensors spec, published papers).
- Code is never copied across incompatible licenses; any standard format specs or algorithms implemented in Mnemosyne are written fresh in Rust under `Apache-2.0 OR MIT`, with proper attribution in docs and comments where an algorithm originates from published literature.
