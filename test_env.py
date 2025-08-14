#!/usr/bin/env python3
"""Quick test script to verify CacheBlend environment"""

import sys
import os

# Set PYTHONPATH
sys.path.insert(0, '/home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend')

print("=" * 60)
print("CacheBlend Environment Test")
print("=" * 60)

# Test imports
try:
    import torch
    print(f"✅ PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA device: {torch.cuda.get_device_name(0)}")
except ImportError as e:
    print(f"❌ PyTorch import failed: {e}")

try:
    import transformers
    print(f"✅ Transformers version: {transformers.__version__}")
except ImportError as e:
    print(f"❌ Transformers import failed: {e}")

try:
    import vllm
    print(f"✅ vLLM version: {vllm.__version__}")
    print(f"   vLLM path: {vllm.__file__}")
except ImportError as e:
    print(f"❌ vLLM import failed: {e}")

try:
    from vllm import LLM, SamplingParams
    print("✅ vLLM LLM and SamplingParams imported successfully")
except ImportError as e:
    print(f"❌ vLLM components import failed: {e}")

# Test basic CacheBlend functionality
try:
    print("\nTesting CacheBlend initialization...")
    llm = LLM(model="mistralai/Mistral-7B-Instruct-v0.2", 
              gpu_memory_utilization=0.3,
              max_model_len=512)
    
    # Check if cache_fuse_metadata exists
    cache_fuse_metadata = llm.llm_engine.model_executor.driver_worker.model_runner.model.model.cache_fuse_metadata
    print(f"✅ CacheBlend features available: {cache_fuse_metadata}")
    
    # Simple inference test
    prompts = ["Hello, my name is"]
    sampling_params = SamplingParams(temperature=0, max_tokens=5)
    outputs = llm.generate(prompts, sampling_params)
    
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"✅ Inference test successful!")
        print(f"   Prompt: {prompt}")
        print(f"   Generated: {generated_text}")
    
except Exception as e:
    print(f"❌ CacheBlend test failed: {e}")

print("\n" + "=" * 60)
print("Environment test completed!")
print("=" * 60)