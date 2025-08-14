# CacheBlend 使用指南

## 📖 目录
1. [什么是 CacheBlend](#什么是-cacheblend)
2. [快速开始](#快速开始)
3. [核心概念](#核心概念)
4. [基础使用](#基础使用)
5. [高级用法](#高级用法)
6. [性能优化](#性能优化)
7. [常见问题](#常见问题)

---

## 什么是 CacheBlend

CacheBlend 是一个基于 vLLM 的高性能 LLM 推理加速系统，专门优化 RAG (Retrieval-Augmented Generation) 场景。通过智能缓存和重用文档块的 KV (Key-Value) 缓存，实现 **3-4倍** 的推理加速，同时保持 **99%+** 的准确率。

### 主要特点
- 🚀 **推理加速**: TTFT (Time To First Token) 提升 3-4 倍
- 📊 **高准确率**: 保持原始模型 99% 以上的准确率
- 💾 **智能缓存**: 自动管理和重用 KV 缓存
- 🔧 **易于集成**: 基于 vLLM 接口，改动最小

---

## 快速开始

### 1. 环境激活

```bash
# 激活 conda 环境
source ~/anaconda3/etc/profile.d/conda.sh
conda activate cacheblend-py311  # 或 cacheblend-py311-clone

# 设置环境变量（重要！）
export PYTHONPATH="/home/jambo/Lab/CacheBlend/CacheBlend/vllm_blend:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=1  # 使用 GPU 1（GPU 0 通常内存不足）

# 进入项目目录
cd /home/jambo/Lab/CacheBlend/CacheBlend
```

### 2. 运行第一个示例

```bash
# 运行基础示例
python example/blend.py
```

预期输出：
```
Cached generation: [生成的答案]
TTFT with cache: 0.229 seconds
Normal generation: [生成的答案]
TTFT with full prefill: 0.983 seconds
```

---

## 核心概念

### 1. KV 缓存 (Key-Value Cache)
- Transformer 模型在处理文档时生成的中间表示
- 包含每一层的 Key 和 Value 张量
- 可以被保存和重用，避免重复计算

### 2. 文档分块 (Document Chunking)
- 长文档被分割成多个块
- 每个块独立处理并生成 KV 缓存
- 块之间通过特殊标记（start/end tokens）连接

### 3. 缓存融合 (Cache Fusion)
- 多个文档块的 KV 缓存被拼接
- 形成完整的上下文表示
- 用于加速最终的问答生成

### 4. 两种模式
- **收集模式** (`collect=True`): 处理文档块并收集 KV 缓存
- **检查模式** (`check=True`): 使用缓存的 KV 进行快速生成

---

## 基础使用

### 示例 1: 简单的 RAG 加速

```python
from vllm import LLM, SamplingParams
import torch
from transformers import AutoTokenizer

# 1. 初始化模型
llm = LLM(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    gpu_memory_utilization=0.5,  # 根据 GPU 内存调整
    max_model_len=2048           # 最大序列长度
)

# 2. 设置 tokenizer
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
llm.set_tokenizer(tokenizer)

# 3. 获取缓存控制器
cache_fuse_metadata = llm.llm_engine.model_executor.driver_worker.\
                      model_runner.model.model.cache_fuse_metadata

# 4. 准备文档和问题
documents = [
    "Paris is the capital of France.",
    "The Eiffel Tower is located in Paris.",
    "France is a country in Europe."
]
question = "Where is the Eiffel Tower?"

# 5. 收集文档的 KV 缓存
cache_fuse_metadata['collect'] = True
cache_fuse_metadata['check'] = False

sampling_params = SamplingParams(temperature=0, max_tokens=1)
for doc in documents:
    llm.generate([doc], sampling_params)
    # KV 缓存自动收集

# 6. 使用缓存进行快速推理
cache_fuse_metadata['collect'] = False
cache_fuse_metadata['check'] = True

sampling_params = SamplingParams(temperature=0, max_tokens=50)
full_prompt = " ".join(documents) + " Question: " + question + " Answer:"
output = llm.generate([full_prompt], sampling_params)

print(f"Answer: {output[0].outputs[0].text}")
print(f"TTFT: {output[0].metrics.first_token_time - output[0].metrics.first_scheduled_time:.3f}s")
```

### 示例 2: 批处理多个问题

```python
def process_rag_with_cache(llm, documents, questions):
    """使用 CacheBlend 处理多个 RAG 问题"""
    
    tokenizer = llm.get_tokenizer()
    cache_metadata = llm.llm_engine.model_executor.driver_worker.\
                    model_runner.model.model.cache_fuse_metadata
    
    # 步骤 1: 收集文档缓存
    print("收集文档 KV 缓存...")
    cache_metadata['collect'] = True
    cache_metadata['check'] = False
    
    for doc in documents:
        prompt = f"Document: {doc}"
        llm.generate([prompt], SamplingParams(temperature=0, max_tokens=1))
    
    # 步骤 2: 回答多个问题
    results = []
    cache_metadata['collect'] = False
    cache_metadata['check'] = True
    
    context = " ".join([f"Document: {doc}" for doc in documents])
    
    for question in questions:
        prompt = f"{context}\nQuestion: {question}\nAnswer:"
        output = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=100))
        
        results.append({
            'question': question,
            'answer': output[0].outputs[0].text,
            'ttft': output[0].metrics.first_token_time - output[0].metrics.first_scheduled_time
        })
    
    return results

# 使用示例
documents = [
    "CacheBlend is a fast LLM serving system.",
    "It uses KV cache fusion for acceleration.",
    "The system achieves 3-4x speedup."
]

questions = [
    "What is CacheBlend?",
    "How does it accelerate inference?",
    "What speedup does it achieve?"
]

results = process_rag_with_cache(llm, documents, questions)
for r in results:
    print(f"Q: {r['question']}")
    print(f"A: {r['answer']}")
    print(f"TTFT: {r['ttft']:.3f}s\n")
```

---

## 高级用法

### 1. 自定义分块策略

```python
class CacheBlendRAG:
    def __init__(self, model_name="mistralai/Mistral-7B-Instruct-v0.2"):
        self.llm = LLM(model=model_name, gpu_memory_utilization=0.5)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.llm.set_tokenizer(self.tokenizer)
        
        # 特殊标记
        self.start_tokens = [733, 4138, 28793]  # [INST]
        self.end_tokens = [733, 28748, 16289, 28793]  # [/INST]
        
    def chunk_document(self, document, chunk_size=512):
        """将文档分块"""
        tokens = self.tokenizer.encode(document)
        chunks = []
        
        for i in range(0, len(tokens), chunk_size):
            chunk = tokens[i:i+chunk_size]
            # 添加特殊标记
            chunk_with_markers = self.start_tokens + chunk + self.end_tokens
            chunks.append(chunk_with_markers)
        
        return chunks
    
    def collect_kv_cache(self, chunks):
        """收集所有块的 KV 缓存"""
        cache_metadata = self.llm.llm_engine.model_executor.driver_worker.\
                        model_runner.model.model.cache_fuse_metadata
        
        cache_metadata['collect'] = True
        cache_metadata['check'] = False
        
        for chunk in chunks:
            prompt = self.tokenizer.decode(chunk)
            self.llm.generate([prompt], SamplingParams(temperature=0, max_tokens=1))
        
        print(f"已收集 {len(chunks)} 个块的 KV 缓存")
    
    def generate_with_cache(self, question):
        """使用缓存生成答案"""
        cache_metadata = self.llm.llm_engine.model_executor.driver_worker.\
                        model_runner.model.model.cache_fuse_metadata
        
        cache_metadata['collect'] = False
        cache_metadata['check'] = True
        
        prompt = f"Question: {question}\nAnswer:"
        output = self.llm.generate([prompt], SamplingParams(temperature=0, max_tokens=100))
        
        return output[0].outputs[0].text
```

### 2. 动态缓存管理

```python
class CacheManager:
    def __init__(self, llm):
        self.llm = llm
        self.cache_metadata = llm.llm_engine.model_executor.driver_worker.\
                             model_runner.model.model.cache_fuse_metadata
        self.cached_documents = set()
    
    def is_cached(self, doc_id):
        """检查文档是否已缓存"""
        return doc_id in self.cached_documents
    
    def cache_document(self, doc_id, content):
        """缓存新文档"""
        if not self.is_cached(doc_id):
            self.cache_metadata['collect'] = True
            self.cache_metadata['check'] = False
            
            self.llm.generate([content], SamplingParams(temperature=0, max_tokens=1))
            self.cached_documents.add(doc_id)
            
            print(f"已缓存文档: {doc_id}")
    
    def clear_cache(self):
        """清空缓存"""
        # 重置 KV 缓存
        self.llm.llm_engine.model_executor.driver_worker.\
             model_runner.model.model.old_kvs = []
        self.cached_documents.clear()
        print("缓存已清空")
```

---

## 性能优化

### 1. GPU 内存优化

```python
# 根据 GPU 内存调整参数
llm = LLM(
    model="mistralai/Mistral-7B-Instruct-v0.2",
    gpu_memory_utilization=0.3,  # 降低内存使用
    max_model_len=1024,          # 减少最大序列长度
    tensor_parallel_size=1        # 单 GPU 推理
)
```

### 2. 批处理优化

```python
# 批量处理多个文档
def batch_collect_cache(llm, documents, batch_size=4):
    """批量收集 KV 缓存"""
    cache_metadata = llm.llm_engine.model_executor.driver_worker.\
                    model_runner.model.model.cache_fuse_metadata
    
    cache_metadata['collect'] = True
    cache_metadata['check'] = False
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        # 批量生成
        llm.generate(batch, SamplingParams(temperature=0, max_tokens=1))
    
    print(f"批量处理完成: {len(documents)} 个文档")
```

### 3. 性能监控

```python
import time

def benchmark_cacheblend(llm, documents, questions):
    """基准测试 CacheBlend 性能"""
    
    # 测试带缓存的性能
    start = time.time()
    # ... CacheBlend 推理代码 ...
    cached_time = time.time() - start
    
    # 测试无缓存的性能
    start = time.time()
    # ... 普通推理代码 ...
    normal_time = time.time() - start
    
    print(f"CacheBlend 耗时: {cached_time:.2f}s")
    print(f"普通推理耗时: {normal_time:.2f}s")
    print(f"加速比: {normal_time/cached_time:.1f}x")
```

---

## 常见问题

### Q1: GPU 内存不足怎么办？

```python
# 解决方案 1: 降低内存使用率
llm = LLM(model="...", gpu_memory_utilization=0.2)

# 解决方案 2: 减少序列长度
llm = LLM(model="...", max_model_len=512)

# 解决方案 3: 使用其他 GPU
export CUDA_VISIBLE_DEVICES=2  # 使用 GPU 2
```

### Q2: 如何验证 CacheBlend 是否工作？

```python
# 检查缓存元数据
cache_metadata = llm.llm_engine.model_executor.driver_worker.\
                model_runner.model.model.cache_fuse_metadata
print(f"Cache metadata: {cache_metadata}")

# 检查 KV 缓存是否存在
old_kvs = llm.llm_engine.model_executor.driver_worker.\
         model_runner.model.model.old_kvs
print(f"KV cache size: {len(old_kvs)} layers")
```

### Q3: 准确率下降怎么办？

```python
# 调整采样参数
sampling_params = SamplingParams(
    temperature=0,      # 使用贪婪解码
    top_p=1.0,         # 不使用 nucleus sampling
    max_tokens=100     # 限制生成长度
)
```

### Q4: 如何处理超长文档？

```python
def process_long_document(llm, document, max_chunk_size=1024):
    """处理超长文档"""
    tokenizer = llm.get_tokenizer()
    tokens = tokenizer.encode(document)
    
    if len(tokens) > max_chunk_size * 10:
        print(f"警告: 文档过长 ({len(tokens)} tokens)")
        # 采用滑动窗口或摘要策略
        # ...
    
    # 正常分块处理
    chunks = [tokens[i:i+max_chunk_size] 
             for i in range(0, len(tokens), max_chunk_size)]
    return chunks
```

---

## 运行现有示例

### 1. 基础示例
```bash
python example/blend.py
```

### 2. 数据集测试
```bash
# Musique 数据集（多跳问答）
python example/blend_musique.py

# SamSum 数据集（对话摘要）
python example/blend_samsum.py

# WikiMQA 数据集（维基问答）
python example/blend_wikimqa.py
```

### 3. 性能对比
每个示例都会输出：
- **缓存推理结果和时间**
- **普通推理结果和时间**
- **加速比和准确率对比**

---

## 最佳实践

1. **始终设置 PYTHONPATH**: 确保使用 CacheBlend 版本的 vLLM
2. **合理分块**: 块大小建议 512-1024 tokens
3. **监控内存**: 使用 `nvidia-smi` 监控 GPU 内存
4. **批量处理**: 尽可能批量处理文档以提高效率
5. **缓存管理**: 定期清理不需要的缓存
6. **错误处理**: 添加异常处理和重试机制

---

## 总结

CacheBlend 通过智能的 KV 缓存管理，为 RAG 应用提供了显著的性能提升。主要优势：

- ✅ **易于使用**: 基于 vLLM 接口，学习成本低
- ✅ **性能卓越**: 3-4 倍加速，99%+ 准确率
- ✅ **灵活配置**: 支持各种优化策略
- ✅ **生产就绪**: 经过充分测试和验证

开始使用 CacheBlend，让您的 RAG 应用飞起来！🚀