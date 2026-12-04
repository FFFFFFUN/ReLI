# Environment Setup

## Requirements

- Python 3.10 or newer
- PyTorch 2.4 or newer
- a CUDA-capable GPU for backbone extraction and paper-scale SAE training
- sufficient local storage for page-token embeddings and serving artifacts

The base installation contains NumPy, PyYAML, and PyTorch:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Add the data readers and one backbone implementation:

```bash
python -m pip install -e ".[data,colqwen]"
python -m pip install -e ".[data,argus]"
python -m pip install -e ".[data,nemotron]"
```

The ColQwen2.5 extra pins `colpali-engine==0.3.13`. Argus and Nemotron use
Transformers, Accelerate, and Safetensors.

## Reconstruction backends

The PyTorch decoder is the portable reference implementation:

```yaml
retrieval:
  reconstruction_backend: torch
```

On Linux CUDA systems, install Triton and select the fused decoder:

```bash
python -m pip install -e ".[nemotron,triton]"
```

```yaml
retrieval:
  reconstruction_backend: triton
```

The committed paper profiles use PyTorch for ColQwen2.5 and Triton for Argus,
Nemotron-4B, and Nemotron-8B. An explicit `triton` request fails if Triton,
CUDA, or a compatible tensor layout is unavailable; it does not silently
change the measurement path. The fused decoder supports recovery budgets
`8`, `16`, `32`, `64`, and `128`.

## Attention implementation

Extraction configurations default to:

```yaml
backbone:
  attention_impl: sdpa
```

FlashAttention wheels are coupled to the local CUDA and PyTorch builds, so the
package does not install one automatically. Install a compatible build
following the upstream instructions before selecting
`attention_impl: flash_attention_2`. The attention backend changes extraction
runtime but not the ReLI artifact format.

## Development checks

Install the development extra and run the unit suite:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

CPU tests cover configuration, artifact identity, sparse access, PyTorch
reconstruction, MaxSim, and evaluation aggregation. Triton numerical tests
require a CUDA runtime.

## Device overrides

Every command accepts `--device`. Extraction and training normally use a CUDA
device:

```bash
reli train --config CONFIG --embedding-dir EMBEDDINGS \
  --evidence-dir EVIDENCE --output-dir OUTPUT --device cuda:0
```

The evaluator defaults to CUDA when available and CPU otherwise. Paper
profiles that explicitly select Triton require CUDA.
