# CacheBlend 环境搭建与复现指南

## 概述

CacheBlend 是一个基于 vLLM 的快速大语言模型推理系统，通过缓存知识融合技术实现 RAG 工作负载的 3-4 倍推理加速。本文档记录了完整的环境搭建过程和关键问题解决方案。

## 系统要求

- **GPU**: NVIDIA GPU with ≥40GB VRAM (tested on RTX A6000)
- **CUDA**: ≥12.1 (tested with CUDA 12.9)
- **Python**: 3.11 (推荐，3.12 也支持但需额外配置)
- **OS**: Linux (tested on Ubuntu)

## 本机环境状态

### 可用的CacheBlend环境

**✅ 推荐环境: `cacheblend-py311`**
- **位置**: `/home/jambo/anaconda3/envs/cacheblend-py311`
- **Python版本**: 3.11.13
- **状态**: 已完整配置，可直接使用
- **CacheBlend版本**: vLLM 0.4.1 with CacheBlend modifications

### 使用方法

```bash
# 激活环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate cacheblend-py311

# 设置必要的环境变量
export PYTHONPATH="/home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=1  # 使用GPU 1，避免GPU 0内存不足

# 切换到项目目录
cd /home/jambo/Lab/CacheBlend/CacheBlend

# 运行示例
python example/blend.py
```

### 重要注意事项

1. **PYTHONPATH必须设置**: 
   ```bash
   export PYTHONPATH="/home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend:$PYTHONPATH"
   ```
   这确保使用修改过的vLLM而不是标准版本

2. **GPU选择**: 
   ```bash
   export CUDA_VISIBLE_DEVICES=1  # 或者2,3
   ```
   GPU 0 通常内存已满，使用GPU 1-3

3. **工作目录**: 
   ```bash
   cd /home/jambo/Lab/CacheBlend/CacheBlend
   ```
   必须在项目根目录运行，确保能找到inputs/文件

4. **内存配置**: 如遇内存不足，可调整：
   ```python
   llm = LLM(model="mistralai/Mistral-7B-Instruct-v0.2", 
             gpu_memory_utilization=0.3,  # 降低内存使用
             max_model_len=1024)           # 减少序列长度
   ```

### 快速验证命令

```bash
# 一键验证环境
source ~/anaconda3/etc/profile.d/conda.sh && \
conda activate cacheblend-py311 && \
export PYTHONPATH="/home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend:$PYTHONPATH" && \
export CUDA_VISIBLE_DEVICES=1 && \
cd /home/jambo/Lab/CacheBlend/CacheBlend && \
python -c "
import vllm
from vllm._C import ops
print('✅ CacheBlend environment ready!')
print('vLLM version:', vllm.__version__)
print('vLLM path:', vllm.__file__)
"
```

### 其他环境状态

**❌ 不可用环境**:
- `lmcache-py312`: 缺少 vLLM 安装
- `lmcache-py24`: 未配置
- 其他环境: 未安装 CacheBlend

  环境搭建步骤

  1. 创建 Conda 环境

  # 创建 Python 3.11 环境
  conda create -n cacheblend-py311 python=3.11 -y
  conda activate cacheblend-py311

  2. 安装基础依赖

  # 安装 PyTorch (根据 CUDA 版本调整)
  pip install torch==2.2.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

  # 安装其他依赖
  pip install transformers==4.55.0
  pip install xformers==0.0.25
  pip install numpy==1.26.4  # 降级避免兼容性问题
  pip install safetensors==0.4.3  # 降级避免 torch.uint64 错误

  3. 克隆并准备 CacheBlend

  git clone <CacheBlend-repo-url>
  cd CacheBlend/CacheBlend
  pip install -r requirements.txt

  关键问题修复

  问题 1: setup.py "2" 依赖解析错误

  症状: ERROR: No matching distribution found for 2

  原因: get_requirements() 函数将注释行和空行包含在依赖列表中

  解决方案: 修改 vllm_blend/setup.py 第 339 行的 _read_requirements 函数：

  def _read_requirements(filename: str) -> List[str]:
      with open(get_path(filename)) as f:
          requirements = f.read().strip().split("\n")
      resolved_requirements = []
      for line in requirements:
          line = line.strip()
          if line.startswith("-r "):
              resolved_requirements += _read_requirements(line.split()[1])
          elif line and not line.startswith("#"):  # 添加过滤条件
              resolved_requirements.append(line)
      return resolved_requirements

  问题 2: CUDA FP8 编译错误

  症状: fatal error: cuda_fp8.h: No such file or directory

  解决方案: 禁用 FP8 支持，修改 vllm_blend/cmake/utils.cmake：

  # 注释掉 FP8 支持
  # if (CUDA_VERSION VERSION_GREATER_EQUAL 11.8)
  #   list(APPEND GPU_FLAGS "-DENABLE_FP8_E5M2")
  # endif()

  # 同时注释 ROCm 的 FP8 支持
  # "-DENABLE_FP8_E4M3"  # Temporarily disabled

  问题 3: ModelConfig None 值错误

  症状: TypeError: unsupported operand type(s) for *: 'int' and 'NoneType'

  解决方案: 在 vllm_blend/vllm/worker/cache_engine.py 中添加兼容性修复：

  1. 在 __init__ 方法中 (第 36-40 行):
  # Fallback for None values (CacheBlend compatibility fix)
  if self.head_size is None:
      self.head_size = model_config.get_hidden_size() // model_config.hf_text_config.num_attention_heads
  if self.num_heads is None:
      self.num_heads = model_config.get_total_num_kv_heads() // parallel_config.tensor_parallel_size if
  model_config.get_total_num_kv_heads() else 8

  2. 在 get_cache_block_size 静态方法中 (第 99-103 行):
  # CacheBlend compatibility fix for None values
  if num_heads is None:
      num_heads = model_config.get_total_num_kv_heads() // parallel_config.tensor_parallel_size if model_config.get_total_num_kv_heads()
  else 8
  if head_size is None:
      head_size = model_config.get_hidden_size() // model_config.hf_text_config.num_attention_heads

  编译安装

  1. 设置编译环境

  cd vllm_blend
  export MAX_JOBS=1
  export TORCH_CUDA_ARCH_LIST="8.6"  # 根据 GPU 架构调整
  export CUDA_VISIBLE_DEVICES=1      # 使用可用的 GPU
  export NVCC_THREADS=1

  2. 清理并编译

  # 清理旧的编译文件
  rm -rf build/ dist/ *.egg-info/

  # 编译 C++/CUDA 扩展
  python setup.py build_ext --inplace

  # 安装 vllm_blend
  pip install -e .

  3. 验证安装

  # 测试导入
  import vllm
  from vllm._C import ops
  print("✅ C extensions loaded successfully")

  # 测试 CacheBlend 功能
  from vllm import LLM
  llm = LLM(model="mistralai/Mistral-7B-Instruct-v0.2",
            gpu_memory_utilization=0.8, dtype='float16')
  cache_fuse_metadata = llm.llm_engine.model_executor.driver_worker.model_runner.model.model.cache_fuse_metadata
  print("✅ CacheBlend features available:", cache_fuse_metadata)

  运行示例

  设置环境变量

  export PYTHONPATH="/path/to/CacheBlend/vllm_blend:$PYTHONPATH"
  export CUDA_VISIBLE_DEVICES=1  # 使用有足够内存的 GPU

  运行基础示例

  cd CacheBlend
  python example/blend.py

  运行数据集基准测试

  # Musique 数据集
  python example/blend_musique.py

  # SamSum 数据集  
  python example/blend_samsum.py

  # WikiMQA 数据集
  python example/blend_wikimqa.py

  性能结果

  成功配置后，您应该看到：

  - 缓存推理 TTFT: ~0.12 秒
  - 完整预填充 TTFT: ~0.5 秒
  - 加速比: 3-4倍
  - 质量: 与完整推理相近的答案质量

  常见问题排查

  1. GPU 内存不足

  # 降低内存使用
  llm = LLM(model="...", gpu_memory_utilization=0.3, max_model_len=1024)

  2. Python 版本问题

  # 确认使用正确的 Python 环境
  which python
  python --version  # 应该是 3.11.x

  3. CUDA 版本不匹配

  # 检查 CUDA 版本
  nvcc --version
  nvidia-smi

  4. 导入错误

  # 确认 PYTHONPATH 设置
  echo $PYTHONPATH
  # 应该包含 vllm_blend 路径

### 5. vLLM路径错误
如果导入的是标准vLLM而不是CacheBlend版本：
```bash
# 检查导入路径
python -c "import vllm; print(vllm.__file__)"
# 应该指向: /home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend/vllm/__init__.py
```

  开发命令

  代码格式化

  cd vllm_blend
  bash format.sh

  运行测试

  cd vllm_blend
  pytest tests/

## 注意事项

1. **内存管理**: RTX A6000 (49GB) 在 GPU 0 可能已被占用，建议使用 GPU 1-3
2. **编译时间**: C++/CUDA 扩展编译可能需要 10-30 分钟
3. **环境隔离**: 强烈建议使用独立的 conda 环境
4. **版本兼容**: NumPy 2.x 和 safetensors 新版本可能导致兼容性问题
5. **FP8 支持**: 当前版本为了兼容性已禁用 FP8，不影响核心功能
6. **环境变量**: 每次使用都必须设置 PYTHONPATH 和 CUDA_VISIBLE_DEVICES
7. **工作目录**: 必须在项目根目录运行示例脚本

## 验证清单

- [ ] Conda 环境创建成功
- [ ] PyTorch 2.2.1 + CUDA 安装正确
- [ ] setup.py 依赖解析修复完成  
- [ ] cmake FP8 支持已禁用
- [ ] cache_engine.py 兼容性修复完成
- [ ] C++/CUDA 扩展编译成功
- [ ] PYTHONPATH 环境变量设置正确
- [ ] GPU 选择合适（避开GPU 0）
- [ ] 基础示例运行正常
- [ ] CacheBlend 功能验证通过
- [ ] 性能基准测试完成

完成以上步骤后，CacheBlend 环境即可正常使用，实现高效的 RAG 推理加速。

## 环境管理脚本

为方便使用，可以创建以下快捷脚本：

### setup_cacheblend.sh
```bash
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
```

使用方法：
```bash
chmod +x setup_cacheblend.sh
source setup_cacheblend.sh
python example/blend.py  # 现在可以直接运行
```