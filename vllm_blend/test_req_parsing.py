#!/usr/bin/env python3
"""Test how setuptools parses the problematic requirements"""

# The install_requires from the trace
install_requires = [
    '# Common dependencies',
    'cmake >= 3.21',
    'ninja  # For faster builds.',
    'psutil',
    'sentencepiece  # Required for LLaMA tokenizer.',
    'numpy',
    'requests',
    'py-cpuinfo',
    'transformers >= 4.40.0  # Required for StarCoder2 & Llava, Llama 3.',
    'tokenizers >= 0.19.1  # Required for Llama 3.',
    'fastapi',
    'uvicorn[standard]',
    'pydantic >= 2.0  # Required for OpenAI server.',
    'prometheus_client >= 0.18.0',
    'tiktoken == 0.6.0  # Required for DBRX tokenizer',
    'lm-format-enforcer == 0.9.8',
    'outlines == 0.0.34 # Requires torch >= 2.1.0',
    'typing_extensions',
    'filelock >= 3.10.4 # filelock starts to support `mode` argument from 3.10.4',
    '',
    '# Dependencies for NVIDIA GPUs',
    'ray >= 2.9',
    'nvidia-ml-py # for pynvml package',
    'vllm-nccl-cu12>=2.18,<2.19  # for downloading nccl library',
    'torch == 2.2.1',
    'xformers == 0.0.25  # Requires PyTorch 2.2.1'
]

print("Testing requirement parsing...")
print(f"Total requirements: {len(install_requires)}")
print()

# Test each requirement to see which ones cause problems
for i, req in enumerate(install_requires):
    req_str = req.strip()
    print(f"{i:2d}: {repr(req_str)}")
    
    if not req_str:
        print("    -> Empty line")
        continue
        
    if req_str.startswith('#'):
        print("    -> Comment line")
        continue
    
    # Try to parse with pkg_resources
    try:
        from pkg_resources import Requirement
        parsed = Requirement.parse(req_str)
        print(f"    -> OK: {parsed}")
    except Exception as e:
        print(f"    -> ERROR: {e}")
        
        # Let's see if setuptools would try to split this somehow
        if ' ' in req_str:
            parts = req_str.split()
            print(f"    -> Split parts: {parts}")
            for j, part in enumerate(parts):
                if part.isdigit() or part == '2':
                    print(f"        *** FOUND DIGIT/2 in part {j}: {repr(part)} ***")
    
    print()