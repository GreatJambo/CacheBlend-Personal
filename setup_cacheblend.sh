#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate cacheblend-py311
export PYTHONPATH="/home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=1
cd /home/jambo/Lab/CacheBlend/CacheBlend
echo "✅ CacheBlend environment activated and ready!"
echo "Current directory: $(pwd)"
echo "Python: $(which python)"
echo "CUDA device: $CUDA_VISIBLE_DEVICES"
echo ""
echo "Available commands:"
echo "  python example/blend.py          # Run basic CacheBlend example"
echo "  python example/blend_musique.py  # Run Musique dataset benchmark"
echo "  python example/blend_samsum.py   # Run SamSum dataset benchmark"
echo "  python example/blend_wikimqa.py  # Run WikiMQA dataset benchmark"