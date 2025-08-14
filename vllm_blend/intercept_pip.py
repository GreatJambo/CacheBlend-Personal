#!/usr/bin/env python3
import os
import sys
import tempfile
import shutil
import subprocess

# Set up environment like pip would
os.environ['CUDA_HOME'] = '/usr/local/cuda'
os.environ['PATH'] = f"{os.environ['CUDA_HOME']}/bin:{os.environ.get('PATH', '')}"
os.environ['LD_LIBRARY_PATH'] = f"{os.environ['CUDA_HOME']}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
os.environ['TORCH_CUDA_ARCH_LIST'] = "8.6"
os.environ['MAX_JOBS'] = "1"

print("=== Intercepting pip installation process ===")

# Create our own temporary directory to examine the build
temp_dir = tempfile.mkdtemp(prefix="debug_vllm_build_")
print(f"Created temp dir: {temp_dir}")

try:
    # First, let's generate the metadata like pip does
    print("Step 1: Generating metadata...")
    
    # Run setup.py dist_info to generate metadata
    result = subprocess.run([
        sys.executable, 'setup.py', 'dist_info', 
        '--egg-base', temp_dir
    ], capture_output=True, text=True, cwd='.')
    
    print("Return code:", result.returncode)
    if result.stdout:
        print("STDOUT:")
        print(result.stdout)
    if result.stderr:
        print("STDERR:")
        print(result.stderr)
    
    # Check what files were created
    print(f"\nFiles created in {temp_dir}:")
    for root, dirs, files in os.walk(temp_dir):
        for file in files:
            file_path = os.path.join(root, file)
            relative_path = os.path.relpath(file_path, temp_dir)
            print(f"  {relative_path}")
            
            # If it's a requires.txt, show its contents
            if file == 'requires.txt':
                print(f"    Contents of {relative_path}:")
                try:
                    with open(file_path, 'r') as f:
                        lines = f.readlines()
                        for i, line in enumerate(lines, 1):
                            print(f"      {i:2d}: {repr(line.rstrip())}")
                            # Check for suspicious lines
                            line_clean = line.strip()
                            if line_clean == '2' or (len(line_clean) <= 2 and line_clean.isdigit()):
                                print(f"        *** FOUND PROBLEMATIC LINE: {repr(line_clean)} ***")
                except Exception as e:
                    print(f"    Error reading file: {e}")

except Exception as e:
    print(f"Error during interception: {e}")
    import traceback
    traceback.print_exc()

finally:
    # Clean up
    try:
        shutil.rmtree(temp_dir)
        print(f"\nCleaned up temp dir: {temp_dir}")
    except Exception as e:
        print(f"Error cleaning up: {e}")