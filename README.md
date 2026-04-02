## 设计思路 v1.0.0
第一阶段必须保证的事
功能正确
模块边界清楚
量化策略易扩展
能在 Qwen/Llama 7B 上跑通
能切换 benchmark 并输出统一结果

第一阶段明确不追求
高性能 kernel
Triton/CUDA backend
paged attention
serving 系统级动态 batching
vLLM 级内存管理


## 架构设计 v1.0.0
### class QuantizationSpec
描述了K和V应该被如何量化
#### 支持详情
K的量化粒度：per tensor，per channel，none
V的量化粒度：per tensor，per token，per head，none
量化精度：fp16/bf16（none），int8，int4，int2
量化算法：对称线性量化优先

##### 推理模式
batch size 小规模
先支持 greedy / temperature=0
标准 HF generate 或你自己的逐步 decode loop

### class KVCacheStore
描述了某一层的KV cache应该如何管理
#### 支持详情
dense contiguous cache
每层独立 cache
支持 prefill + decode append

### class ModelAdapter
描述“如何把 HuggingFace 模型的 attention forward 接上你的量化 cache”。
框架内部只支持[B, H_kv, T, D]的tensor，如果不是需要转化成这种格斯
### Pipeline
YAML Config
   ↓
Experiment Builder
   ↓
QuantizationSpec + CachePolicy + ModelAdapter
   ↓
Patched HF Model
   ↓
Prefill / Decode with Quantized KV Cache
   ↓
Evaluation Runner
   ↓
Metrics / Logs / Dumps