# 🚀 Intel NPU Acceleration Library

![Intel NPU Acceleration Banner](intel_npu_lib/docs/assets/banner.png)

[![CI](https://github.com/Harish-Madhavan/NPU_accel/actions/workflows/ci.yml/badge.svg)](https://github.com/Harish-Madhavan/NPU_accel/actions/workflows/ci.yml)
[![Intel](https://img.shields.io/badge/Intel-OpenVINO%202026%2B-blue)](https://github.com/openvinotoolkit/openvino)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![NPU](https://img.shields.io/badge/Hardware-Intel--NPU-brightgreen)](https://www.intel.com/content/www/us/en/products/docs/processors/core-ultra/ai-pc.html)

**Intel NPU Acceleration** is a high-performance, drop-in PyTorch backend extension that bridges standard PyTorch workflows and the dedicated **Neural Processing Unit (NPU)** found in modern Intel® Core™ Ultra processors.

> **Zero Learning Curve**: Designed to require **no knowledge beyond standard PyTorch**. All low-level Intel oneAPI Level Zero optimizations (Turbo frequency boost, aggressive QDQ operator fusion, zero-copy buffer leasing, multi-stream parallel command queues, and high-priority micro-scheduler dispatch) are **automatically enabled out of the box**.

---

## 📑 Table of Contents
- [✨ Out-of-the-Box Optimizations](#-out-of-the-box-optimizations)
- [💻 System Requirements](#-system-requirements)
- [🛠️ Installation](#-installation)
- [🚀 Quick Start (Pure PyTorch)](#-quick-start-pure-pytorch)
- [🏋️ Seamless Training on NPU](#️-seamless-training-on-npu)
- [💾 Stateful LLM KV-Caching](#-stateful-llm-kv-caching)
- [📋 Supported Operators](#-supported-operators)
- [📂 Examples & Documentation](#-examples--documentation)
- [🧪 Testing & Verification](#-testing--verification)
- [🗺️ Roadmap](#️-roadmap)

---

## ✨ Out-of-the-Box Optimizations

When you use `intel_npu_acceleration`, the following hardware optimizations are applied automatically by default:

* **⚡ Automatic Level Zero Turbo Boost:** Operates NPU matrix execution units at peak turbo frequencies.
* **🛡️ Driver Memory Pool Preservation:** Disables idle memory pruning (`NPU_DISABLE_IDLE_MEMORY_PRUNING=YES`) to eliminate TLB invalidation and deallocation latency.
* **🚀 Concurrent Hardware Command Queues:** Unlocks parallel non-blocking execution across multi-stream hardware queues (`NPU_RUN_INFERENCES_SEQUENTIALLY=NO`).
* **🧠 Aggressive Operator & Quantization Fusion:** Applies optimization level 2 compilation (`NPU_QDQ_OPTIMIZATION_AGGRESSIVE=YES`).
* **🔄 Zero-Copy Buffer Leasing:** Reuses pre-allocated device memory to eliminate host-to-device copying overhead.
* **📦 Standard PyTorch Device Parity:** Familiar `is_available()`, `device_count()`, `get_device_name()`, `empty_cache()`, and `synchronize()` APIs.

---

## 💻 System Requirements

| Component | Minimum Requirement | Recommended |
| :--- | :--- | :--- |
| **Processor** | Intel® Core™ Ultra (Series 1 or newer) | Intel® Core™ Ultra 7 / 9 |
| **NPU Driver** | Intel® NPU Driver version 31.0.100.x | Latest version from [Intel Support](https://www.intel.com/content/www/us/en/support/articles/000095856/processors.html) |
| **OS** | Windows 11 (64-bit) / Ubuntu 22.04 LTS | Windows 11 |
| **Python** | 3.10 | 3.12 (tested in CI) |
| **PyTorch** | 2.1.0 | 2.4+ / 2.6+ |
| **OpenVINO** | 2026.0.0 | Latest 2026.x+ |
| **NumPy** | 1.24 | Latest compatible |

---

## 🛠️ Installation

### Prerequisites
- **Python** 3.10+ (3.11 / 3.12 recommended)
- **Intel NPU driver** 31.0.100.x+ ([Intel Support](https://www.intel.com/content/www/us/en/support/articles/000095856/processors.html))
- **Windows**: Visual Studio 2022 with *Desktop development with C++* (provides `cl.exe`)
- **Linux**: `sudo apt install build-essential python3-dev`

### Option 1 — Automated Installer (Recommended)
```bash
# Clone the repository
git clone https://github.com/Harish-Madhavan/NPU_accel.git
cd NPU_accel

# Single command to setup prerequisites, compile C++ extension, and verify hardware
python install.py
```
> Automatically validates Python (>=3.10), configures dependencies, detects your C++ compiler (MSVC on Windows, GCC/Clang on Linux with graceful pure-Python fallback), builds the Level Zero extension inplace, installs in editable mode, and runs an automated hardware self-test!

### Option 2 — Standard Pip Install (From Repository Root)
```bash
git clone https://github.com/Harish-Madhavan/NPU_accel.git
cd NPU_accel

# CPU-only PyTorch is enough (much smaller download than the default CUDA wheel)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install openvino "numpy>=1.24"

# Install package directly from the repository root
pip install --no-build-isolation --no-deps -e .
```

Environment knobs for the build:
| Variable | Effect |
| :--- | :--- |
| `NPU_NO_BUILD_EXT=1` | Skip the C++ extension (pure-Python / CPU-fallback install) |
| `NPU_VERBOSE_BUILD=1` | Verbose OpenVINO header/lib discovery logging |
| `OPENVINO_DIR` / `INTEL_OPENVINO_DIR` | Extra hint for a non-PyPI OpenVINO toolkit install |

### Verify Hardware Acceleration & Run Self-Test
```bash
# Print comprehensive diagnostic report (also installed as `intel-npu-info`)
python -m intel_npu_acceleration --info

# Run end-to-end hardware acceleration verification self-test
python -m intel_npu_acceleration --self-test

# Print version info or clear the on-disk compiled-model cache
python -m intel_npu_acceleration --version
python -m intel_npu_acceleration --clear-cache
```
Or directly from Python:
```python
import intel_npu_acceleration as npu

print(f"NPU Available : {npu.is_available()}")
print(f"Device Name   : {npu.get_device_name()}")
npu.self_test()  # Verifies hardware, PyTorch device placement, and numerics
```

### Troubleshooting
| Symptom | Fix |
| :--- | :--- |
| `cl.exe not found` / MSVC error | Install VS 2022 *Desktop development with C++*, or run from a Developer Prompt / `python install.py` |
| OpenVINO headers/libs not found (stub-mode warning) | `pip install "openvino>=2026.0.0"`, or set `OPENVINO_DIR` to a toolkit install |
| `pip install -e .` downloads a huge CUDA torch | Pre-install CPU torch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| Compiled-model cache grows unbounded | Set `INTEL_NPU_CACHE_DIR` (or `NPU_CACHE_DIR`) to a dedicated folder; prune with `python -m intel_npu_acceleration --clear-cache` |
| No NPU hardware | Library still imports and falls back to CPU; `npu.is_available()` returns `False` |
| Python process hangs on exit after NPU runs | OpenVINO telemetry does a blocking network send with no timeout on Windows. Opt out persistently with `opt_in_out --opt_out` (ships with `pip install openvino`) |
| NPU driver errors / wedged device after a failed compile | A crashed NPU compile can wedge driver state (unkillable processes, later compiles failing). Reboot, or disable/re-enable the Intel AI Boost device in Device Manager, then retry |

---

## 🚀 Quick Start (Pure PyTorch)

### 1. Standard PyTorch Syntax (`model.to("npu")` & `torch.compile`)

Use your normal PyTorch patterns. The library automatically routes execution to the Intel NPU:

```python
import torch
import intel_npu_acceleration  # Auto-registers 'npu' device, torch.npu, and Dynamo backend!

# Option A: Standard PyTorch device movement (.to("npu"))
model = torch.nn.Linear(128, 10).to("npu")
x = torch.randn(2, 128, device="npu")
out = model(x)

# Option B: PyTorch 2.x torch.compile
compiled_model = torch.compile(model, backend="npu")
out2 = compiled_model(x)

# Option C: Universal PyTorch Accelerator (PyTorch 2.4+)
assert torch.accelerator.is_available()
torch.accelerator.synchronize()
```

### 2. Standard `torch.npu` APIs

```python
import torch
import intel_npu_acceleration

# Device inspection & memory management
print(f"NPU Available : {torch.npu.is_available()}")
print(f"Device Name   : {torch.npu.get_device_name(0)}")
print(f"Device Count  : {torch.npu.device_count()}")

# Level Zero command streams and synchronization
with torch.npu.device(0):
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        out = model(x)
    stream.synchronize()

torch.npu.synchronize()
torch.npu.empty_cache()

# Automatic Mixed Precision
with torch.autocast(device_type="npu", dtype=torch.float16):
    out = model(x)
```

---

## 🏋️ Seamless Training on NPU

Both forward inference and backward autograd passes are accelerated on the NPU, paired with fused hardware optimizers (`NPUAdam`, `NPUAdamW`, `NPUSGD`) and `clip_grad_norm_`:

```python
import torch
import intel_npu_acceleration as npu
from intel_npu_acceleration.optim import NPUAdamW, clip_grad_norm_

# Build model using NPU drop-in layers (or standard PyTorch modules)
model = torch.nn.Sequential(
    npu.nn.Linear(128, 64),
    npu.nn.RMSNorm(64),
    npu.nn.Linear(64, 10),
)

criterion = npu.nn.MSELoss()
optimizer = NPUAdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

x = torch.randn(16, 128)
target = torch.randn(16, 10)

# Training loop: forward, backward gradients, and parameter updates all run on NPU
for epoch in range(10):
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, target)
    loss.backward()      # Level Zero accelerated backward pass!
    clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()     # Fused NPU hardware optimizer step!
    print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
```

Weight quantization (INT8 per-channel and packed INT4) is also available via `npu.quantize(...)` and `npu.functional.quantized_linear`.

---

## 💾 Stateful LLM KV-Caching

Eliminates CPU-to-NPU bus memory transfer latency by maintaining autoregressive KV-cache tensors directly inside the NPU hardware registers:

```python
import torch
import intel_npu_acceleration as npu

# Instantiate stateful cache for autoregressive decoding
kv_cache = npu.nn.NPUStatefulKVCache(
    batch_size=1, max_seq_len=2048, num_heads=32, head_dim=64
)

# Compile stateful model with zero CPU host-to-device cache transfer overhead
npu_model = npu.compile(kv_cache, torch.randn(1, 1, 32, 64), strict=True)
```

### 🦙 Run SmolLM2-135M on Intel NPU

Execute Hugging Face's `SmolLM2-135M` at **~56–60 tokens/second** (~17.5 ms decode latency per token) natively on Intel Core Ultra NPU using zero-transfer hardware state registers (`NPUStatefulKVCache`), fused QKV/MLP projections, and instant binary blob caching (`.blob`):

```python
from intel_npu_acceleration.llm import NPUCausalLM

# Load and compile model for NPU with a single high-level API call
model = NPUCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M", max_seq_len=256)

# Generate text with zero CPU host-to-device KV transfer overhead
output = model.generate(
    "The capital of France is",
    max_new_tokens=40,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=1.1,
)
print(output)

# Or stream tokens as they are decoded
for chunk in model.stream_generate("The capital of France is", max_new_tokens=40):
    print(chunk, end="", flush=True)
```

The direct stateful loader (`NPUCausalLM`) supports Hugging Face **`llama`**, **`mistral`**, **`qwen2`**, **`qwen3`**, **`gemma2`**, and **`phi3`** checkpoints with:
- `silu`/`swish`, `gelu`, and `gelu_pytorch_tanh` MLP activations
- `default`, `linear`, and `llama3` RoPE scaling
- Mistral sliding-window attention and tied input/output embeddings
- Bias-free MLP projections (unsupported architectures/features fail fast with a `ValueError`)

Other model families can use the general PyTorch compiler path (`torch.compile(model, backend="npu")`) when their operators are supported.

For tokenizers with a chat template, pass role/content messages directly:

```python
reply = model.generate(
    [{"role": "user", "content": "Summarize how an NPU helps inference."}],
    max_new_tokens=40,
)
```

Or run the bundled example directly:

```powershell
# Autoregressive generation (loads pre-compiled hardware binary instantly in ~0.35s!)
python examples/smollm2.py --prompt "The capital of France is" --max-new-tokens 40

# Custom prompt & sampling
python examples/smollm2.py --prompt "Artificial intelligence on Intel NPUs enables" --temperature 0.7

# Run instruction-tuned SmolLM2-135M-Instruct
python examples/smollm2.py --model-id "HuggingFaceTB/SmolLM2-135M-Instruct" --prompt "Explain quantum computing in one sentence."
```

### ⚡ Persistent Hardware Binary Caching (`.blob`)

Export pre-compiled Level Zero hardware binaries to disk and reload them in fractions of a second, eliminating PyTorch FX tracing, OpenVINO IR conversion, and CPU compiler overhead:

```python
import intel_npu_acceleration as npu

# Option A: Compile and export hardware binary blob
npu_model = npu.compile_to_npu(model, example_inputs, precision="fp16")
npu.export_compiled_model(npu_model, "npu_cache/my_model.blob")

# Option B: Instant sub-second reload on subsequent application launches
npu_model = npu.import_compiled_model("npu_cache/my_model.blob", clone_outputs=False)
out = npu_model(*inputs)

# Option C: Export OpenVINO Intermediate Representation (.xml / .bin) for Netron inspection
xml_path = npu.export_openvino_ir(model, example_inputs, "npu_cache/model.xml")
```

---

## 📋 Supported Operators

For a full operator matrix comparing Eager Mode, Graph Mode, and Autograd Backward passes, see [SUPPORTED_OPS.md](SUPPORTED_OPS.md).

---

## 📂 Examples & Documentation

### Bundled Examples (`examples/`)
| Script | Purpose |
| :--- | :--- |
| [`examples/smollm2.py`](examples/smollm2.py) | SmolLM2-135M / Instruct autoregressive generation via `NPUCausalLM` |
| [`examples/tiny_llama.py`](examples/tiny_llama.py) | Stateful Llama-style decoder inference demo |
| [`examples/mnist_training.py`](examples/mnist_training.py) | End-to-end training loop on Intel NPU |
| [`examples/async_pipelined_inference.py`](examples/async_pipelined_inference.py) | Multi-stream async pipelining and `batch_infer` throughput demo |
| [`examples/benchmark_npu_matmul.py`](examples/benchmark_npu_matmul.py) | Matrix multiplication latency and TFLOPS benchmark |
| [`examples/benchmark_vanilla_openvino_matmul.py`](examples/benchmark_vanilla_openvino_matmul.py) | Vanilla OpenVINO baseline MatMul benchmark |
| [`examples/profile_npu_models.py`](examples/profile_npu_models.py) | Model profiling script |

### Guides (`intel_npu_lib/docs/`)
- [Getting Started](intel_npu_lib/docs/getting_started.md) — environment setup and first steps
- [Stateful Memory](intel_npu_lib/docs/stateful_memory.md) — `NPUStatefulKVCache` and hardware state registers
- [Async Pipeline](intel_npu_lib/docs/async_pipeline.md) — multi-stream async execution and buffer leasing
- [Hybrid Partitioning](intel_npu_lib/docs/hybrid_partitioning.md) — automatic NPU/CPU graph splitting
- [Developer Guide](intel_npu_lib/docs/developer_guide.md) — extending operators and backend internals

---

## 🧪 Testing & Verification

Run the full automated test suite:
```powershell
cd intel_npu_lib
pytest
```
* **Status**: 363 tests collected across 38 test files (hardware-only `@pytest.mark.npu` tests automatically skip when no NPU driver is present; upstream `torch.jit.trace` deprecation warnings from OpenVINO conversion are suppressed both in-library and via pytest `filterwarnings`).

### Continuous Integration
GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs automatically on pushes/PRs to `main` (and on manual `workflow_dispatch`):
- **Lint**: Runs `ruff check .` in a fast parallel Ubuntu job across the package, `examples/`, and root `setup.py`.
- **Build & Test**: Runs on `windows-latest` and `ubuntu-latest` with **Python 3.12**, compiling the C++20 `_C` extension (with `ccache`), installing the package, running `pytest` with coverage and JUnit XML reporting, and disabling OpenVINO telemetry (`opt_in_out --opt_out`).
- **Wheel Verification**: Builds the wheel, verifies it bundles `py.typed` and the compiled `_C` extension (`.pyd`/`.so`), reinstalls it, and smoke-tests `intel-npu-info`.
- **Artifacts**: Uploads built wheels plus test/coverage reports (`test-results.xml`, `coverage.xml`, `htmlcov/`) with 14-day retention.

---

## 🗺️ Roadmap

See [`intel_npu_lib/ROADMAP.md`](intel_npu_lib/ROADMAP.md) for the audited current-state inventory, the "proper backend" definition of done, and phased milestones (conformance, packaging, performance gating, model coverage, training, docs, ecosystem).
