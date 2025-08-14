#!/usr/bin/env python3
import os
import sys

def get_path(relative_path):
    return os.path.join('.', relative_path)

def _read_requirements(filename):
    print(f"Reading {filename}...")
    with open(get_path(filename)) as f:
        content = f.read().strip()
    print(f"Content length: {len(content)}")
    requirements = content.split("\n")
    resolved_requirements = []
    for line_num, line in enumerate(requirements):
        if line.startswith("-r "):
            sub_file = line.split()[1]
            print(f"  Including {sub_file} from line {line_num}")
            resolved_requirements += _read_requirements(sub_file)
        else:
            resolved_requirements.append(line)
    return resolved_requirements

def main():
    print("Debugging requirements parsing...")
    try:
        reqs = _read_requirements("requirements-cuda.txt")
        print(f"\nTotal requirements: {len(reqs)}")
        
        problematic = []
        for i, req in enumerate(reqs):
            req_clean = req.strip()
            if not req_clean or req_clean.startswith('#'):
                continue
            if req_clean.isdigit() or len(req_clean) <= 2:
                problematic.append((i, req_clean))
        
        if problematic:
            print("\nProblematic requirements found:")
            for i, req in problematic:
                print(f"  Index {i}: {repr(req)}")
        else:
            print("\nNo obviously problematic requirements found")
            
        print("\nAll non-comment requirements:")
        for i, req in enumerate(reqs):
            req_clean = req.strip()
            if req_clean and not req_clean.startswith('#'):
                print(f"  {i}: {repr(req_clean)}")
                
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()