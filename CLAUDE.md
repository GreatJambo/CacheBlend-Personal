# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CacheBlend is a fast Large Language Model serving system that implements cached knowledge fusion, built on top of vLLM. The implementation focuses on optimizing inference performance through intelligent caching mechanisms for Retrieval-Augmented Generation (RAG) workloads.

## Architecture

### Core Components

1. **vllm_blend/**: Modified vLLM implementation with CacheBlend features
   - Custom attention mechanisms with KV cache fusion capabilities
   - Modified model runners supporting cache collection and checking modes
   - Integration points in `vllm/attention/layer.py` and model files

2. **example/**: Demonstration scripts showing CacheBlend usage patterns
   - `blend.py`: Basic CacheBlend inference example
   - `blend_musique.py`, `blend_samsum.py`, `blend_wikimqa.py`: Dataset-specific benchmarks
   - Cache fusion workflow: collect KV caches from document chunks, then fuse for accelerated generation

3. **inputs/**: Pre-formatted JSON datasets for testing

### Key Concepts

- **Cache Fusion Metadata**: Controls cache collection and checking modes via `cache_fuse_metadata` dict
- **Chunk Processing**: Documents are processed in chunks with special start/end tokens
- **KV Cache Management**: Stores and concatenates key-value pairs from transformer layers for reuse

## Development Commands

### Installation
```bash
cd vllm_blend
pip install -e .
cd ..
pip install -r requirements.txt
```

### Running Examples
```bash
# Basic CacheBlend demo
python example/blend.py

# Dataset benchmarks (replace dataset_name with musique, samsum, or wikimqa)
python example/blend_musique.py
```

### Code Quality
```bash
cd vllm_blend

# Format code (yapf, ruff, isort, codespell)
bash format.sh

# Format all files
bash format.sh --all

# Type checking (runs mypy on various modules)
bash format.sh  # includes mypy checks
```

### Testing
```bash
cd vllm_blend
pytest tests/
```

## Important Implementation Details

- **Model Requirements**: Nvidia GPU with >=40 GB memory, CUDA >= 12.1, Python >= 3.9
- **Cache Modes**: 
  - `collect=True`: Gather KV caches from chunks
  - `check=True`: Use cached KVs for generation
  - Both `False`: Normal inference without caching
- **Token Processing**: Special attention to start/end tokens when concatenating chunks
- **Layer Access**: Direct manipulation of transformer layer KV caches via `llm_layers[j].self_attn.hack_kv`