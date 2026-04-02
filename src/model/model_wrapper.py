# 1. 加载底层模型
# 2. 统一prefill和decode的调用方式
# 3. 暴露出每层的KV
# 4. 同时支持通过hook获取KV
# 5. 不负责KV cache的存储管理、量化、benchmark/eval
import torch
from cache.kv_cache_store import CacheBlock, KVCacheEntry, KVCache
class ModelWrapper:
    def __init__(self, model, device, dtype, capture_mode,eval_mode=False,tokenizer=None):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.capture_mode = capture_mode
        self.eval_mode = eval_mode
        self.tokenizer = tokenizer
        self.kv_cache = KVCache()
    
    # prefill阶段调用，输入是prompt，输出是hidden state和KV
    def prefill(self, input_ids, attention_mask, position_ids):
        # 1. 输入处理：input_ids, attention_mask, position_ids -> model输入格式
        # 2. 模型前向计算，获取hidden state和KV
        # 3. 返回hidden state和KV
        pass
    # decode阶段调用，输入是当前token和历史KV，输出是当前hidden state和新的KV
    def decode(self, input_ids, attention_mask, position_ids):
        # 1. 输入处理：input_ids, attention_mask, position_ids -> model输入格式
        # 2. 模型前向计算，获取hidden state和新的KV
        # 3. 返回hidden state和新的KV

        pass
    
    