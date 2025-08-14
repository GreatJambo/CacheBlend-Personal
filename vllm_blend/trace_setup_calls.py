#!/usr/bin/env python3
"""
Script to trace how setup.py gets called by pip and identify where "2" comes from
"""
import sys
import os

# Backup the original setup function
original_setup = None

def trace_setup(*args, **kwargs):
    """Wrapper around setup to trace calls"""
    print(f"=== setup() called ===")
    print(f"args: {args}")
    print(f"kwargs keys: {list(kwargs.keys())}")
    
    if 'install_requires' in kwargs:
        install_requires = kwargs['install_requires']
        print(f"install_requires type: {type(install_requires)}")
        print(f"install_requires length: {len(install_requires) if hasattr(install_requires, '__len__') else 'N/A'}")
        print(f"install_requires content:")
        
        if isinstance(install_requires, (list, tuple)):
            for i, req in enumerate(install_requires):
                req_str = str(req).strip()
                print(f"  {i:2d}: {repr(req_str)}")
                
                # Check for the problematic "2"
                if req_str == '2' or (len(req_str) <= 2 and req_str.isdigit()):
                    print(f"      *** FOUND PROBLEMATIC REQUIREMENT: {repr(req_str)} ***")
                    print(f"      Type: {type(req)}")
                    print(f"      Raw: {repr(req)}")
        else:
            print(f"  Content (not list/tuple): {repr(install_requires)}")
    
    # Call the original setup
    return original_setup(*args, **kwargs)

# Monkey patch setup
try:
    from setuptools import setup
    original_setup = setup
    
    # Replace setup in setuptools module  
    import setuptools
    setuptools.setup = trace_setup
    
    # Also replace in the global namespace if it exists
    if 'setup' in globals():
        globals()['setup'] = trace_setup
        
    print("Setup tracing enabled")
    
except Exception as e:
    print(f"Failed to setup tracing: {e}")

# Import the actual setup.py to trigger the setup call
try:
    # Add current directory to path
    sys.path.insert(0, '.')
    
    # Simulate pip's call
    sys.argv = ['setup.py', 'egg_info', '--egg-base', '/tmp']
    
    print(f"Simulating pip call with argv: {sys.argv}")
    
    # Import setup.py - this should trigger our traced setup call
    import setup as setup_module
    
except Exception as e:
    print(f"Error during setup.py import/execution: {e}")
    import traceback
    traceback.print_exc()