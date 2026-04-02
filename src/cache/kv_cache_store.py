# 最核心的cache管理
# 它负责：

# 单层 K/V cache 的创建
# prefill 写入
# decode append
# 读取当前 cache
# reset

import torch

# 一个block表示一个事件，包含一个tensor和它的类型（K cache or V cache）

class CacheBlock:
    def __init__(
        self,
        data,
        cache_type,
    ):
    
        self.data = data #[B,H,T,D]
        self.dtype = data.dtype
        self.type = cache_type #K cache or V cache



# kv cache block组成了一个层的cache，包含K和V
class KVCacheEntry:
    # KV cache 初始化：K和V两个空list
    def __init__(self):
        self.k_cache = list()
        self.v_cache = list()
        
    # Decode阶段写入，append
    def append(self, k_cache_block: CacheBlock, v_cache_block: CacheBlock):
        # 合法性检查：
        if not isinstance(k_cache_block, CacheBlock):
            raise TypeError("k_cache_block must be CacheBlock")
        if not isinstance(v_cache_block, CacheBlock):
            raise TypeError("v_cache_block must be CacheBlock")

        if k_cache_block.type != "K cache":
            raise ValueError("k_cache_block type must be 'K cache'")
        if v_cache_block.type != "V cache":
            raise ValueError("v_cache_block type must be 'V cache'")

        if k_cache_block.data.shape != v_cache_block.data.shape:
            raise ValueError(
                "K/V block shape mismatch: {} vs {}".format(
                    tuple(k_cache_block.data.shape),
                    tuple(v_cache_block.data.shape),
                )
            )

        self.k_cache.append(k_cache_block)
        self.v_cache.append(v_cache_block)

    
    # 读取当前cache，返回一个包含所有K和V block的列表
    def read(self):
        return self.k_cache, self.v_cache

    def reset(self):
        self.k_cache = list()
        self.v_cache = list()

# 最终的KV cache，由不同layer组成，每层是一个KVCacheEntry
class KVCache:
    def __init__(self, layer_num):
        self.layers = dict()  # key: layer_idx, value: KVCacheEntry
        self.layer_num = layer_num
        for i in range(layer_num):
            self.layers[i] = KVCacheEntry()
    
    # decode阶段写入：append一个block
    def append_layer_cache(self, layer_idx, k_cache_block, v_cache_block):
        # 合法性检查：
        if layer_idx not in self.layers:
            self.layers[layer_idx] = KVCacheEntry()
        self.layers[layer_idx].append(k_cache_block, v_cache_block)

    # 读取当前cache，返回一个包含所有层的K和V block的字典
    def read_cache(self):
        cache_dict = dict()
        for layer_idx, kv_entry in self.layers.items():
            cache_dict[layer_idx] = {
                "layer_idx": layer_idx,
                "k_cache": kv_entry.k_cache,
                "v_cache": kv_entry.v_cache,
            }
        return cache_dict
    
    def reset_cache(self):
        self.layers = dict()
        self.total_cache_size = 0
        for i in range(self.layer_num):
            self.layers[i].reset()

