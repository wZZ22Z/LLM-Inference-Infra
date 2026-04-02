如何管理KV cache，主要负责prefill阶段一次性扩张和decode阶段将一个token生成的KV cache append到KV cache里
KV cache采用最简单实现：list[block, block, ...] v1.0.0
每个block表示一个写入事件
