#!/usr/bin/env python3
import sys
import os

# Add current directory to path
sys.path.insert(0, '.')

# Mock sys.argv to avoid setup.py command issues
original_argv = sys.argv[:]
sys.argv = ['setup.py', 'egg_info']  # Safe command that just generates metadata

print("=== Debug Setup.py Execution ===")
print(f"Python version: {sys.version}")
print(f"Current directory: {os.getcwd()}")
print(f"sys.argv: {sys.argv}")

try:
    # Import and examine the setup functions step by step
    print("\n=== Step 1: Testing imports ===")
    import torch
    print(f"✓ torch imported: {torch.__version__}")
    
    from packaging.version import Version, parse
    print("✓ packaging imported")
    
    print("\n=== Step 2: Testing environment detection ===")
    import setup
    print(f"✓ setup.py imported")
    
    print(f"CUDA available: {setup._is_cuda()}")
    print(f"HIP available: {setup._is_hip()}")
    print(f"Neuron available: {setup._is_neuron()}")
    print(f"CPU target: {setup._is_cpu()}")
    
    print("\n=== Step 3: Testing requirements parsing ===")
    reqs = setup.get_requirements()
    print(f"Total requirements returned: {len(reqs)}")
    
    print("\n=== Step 4: Examining requirements ===")
    problematic = []
    for i, req in enumerate(reqs):
        req_clean = req.strip()
        if not req_clean or req_clean.startswith('#'):
            continue
        
        # Check for suspicious short requirements
        if len(req_clean) <= 2 or req_clean.isdigit():
            problematic.append((i, req_clean))
            print(f"*** SUSPICIOUS: Index {i}: {repr(req_clean)}")
        elif req_clean in ['2', '3', '4', '5', '6', '7', '8', '9']:
            problematic.append((i, req_clean))  
            print(f"*** DIGIT FOUND: Index {i}: {repr(req_clean)}")
    
    if not problematic:
        print("No obviously problematic requirements found in get_requirements()")
        
    print(f"\nFirst 10 non-comment requirements:")
    count = 0
    for i, req in enumerate(reqs):
        req_clean = req.strip()
        if req_clean and not req_clean.startswith('#'):
            print(f"  {i}: {repr(req_clean)}")
            count += 1
            if count >= 10:
                break
    
    print("\n=== Step 5: Testing setup() call simulation ===")
    
    # Try to simulate what setup() does with requirements
    print("Simulating setuptools install_requires processing...")
    
    # Test if the issue is in how setuptools processes the requirements
    from setuptools import setup as real_setup
    
    print("Requirements that would be passed to setuptools:")
    for i, req in enumerate(reqs):
        if req.strip() and not req.strip().startswith('#'):
            try:
                # Try to parse requirement
                from pkg_resources import Requirement
                parsed = Requirement.parse(req.strip())
                print(f"  ✓ {i}: {req.strip()} -> {parsed}")
            except Exception as e:
                print(f"  ✗ {i}: {req.strip()} -> ERROR: {e}")
                
    
except Exception as e:
    print(f"\nERROR during debugging: {e}")
    import traceback
    traceback.print_exc()

finally:
    # Restore original argv
    sys.argv = original_argv
    print(f"\nRestored sys.argv: {sys.argv}")