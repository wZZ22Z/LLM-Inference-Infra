# 接受一个QuantizationConfig对象，初始化一个Quantizer对象，并实现quantize和dequantize方法的基类。
import torch
from .config import QuantizationConfig
class Quantizer:
    def __init__(self, qconfig):
        self.qconfig = qconfig
        self.eps = 1e-8  # 避免除以零

    # ToDo：x的校验应该放在最上层入口进行，而不是每个量化函数都重复校验。
    def quantize(self, x):
        if self.qconfig.enabled:
            return self._quantize_impl(x)
        else:
            # 未启用量化，直接返回原始精度的张量
            return x
    
    def _quantize_impl(self, x):#
        # 根据量化配置中的granularity选择不同的量化方法
        if self.qconfig.granularity == "per_token":
            return self._quantize_per_token(x)
        elif self.qconfig.granularity == "per_head":
            return self._quantize_per_head(x)
        elif self.qconfig.granularity == "per_channel":
            return self._quantize_per_channel(x)
        elif self.qconfig.granularity == "per_tensor":
            return self._quantize_per_tensor(x)
        else:
            raise ValueError(f"Unknown quantization granularity: {self.qconfig.granularity}")
    # ToDo：当前实现中不同bit走了几乎相同的量化逻辑，可以合并成一个函数，把scale作为输入 ✅

    def _validate_quant_input(self, x):
        if x.ndim != 4:
            raise ValueError(f"Expected x to have shape [B, H, T, D], got {tuple(x.shape)}")

        if not x.is_floating_point():
            raise TypeError(f"Expected floating-point tensor, got dtype={x.dtype}")


    def _get_qrange(self):
        if self.qconfig.qdtype == "int2":
            return -2, 1
        elif self.qconfig.qdtype == "int4":
            return -8, 7
        elif self.qconfig.qdtype == "int8":
            return -128, 127
        else:
            raise ValueError(f"Unknown quantization dtype: {self.qconfig.qdtype}")


    def _symmetric_quantize(self, x, reduce_dims):
        qmin, qmax = self._get_qrange()
        absmax = x.abs().amax(dim=reduce_dims, keepdim=True)
        scale = absmax / max(qmax, 1)
        scale = torch.clamp(scale, min=self.eps)

        qx = torch.round(x / scale)
        qx = torch.clamp(qx, qmin, qmax).to(torch.int8)
        return qx, scale


    def _quantize_per_token(self, x):
        """
        Per-token linear quantization.

        Expected input:
            x: [B, H, T, D]

        Definition:
            each token vector x[b, h, t, :] uses one independent scale.
            For symmetric quantization:
                scale shape = [B, H, T, 1]
                qx shape    = [B, H, T, D]

        Symmetric Returns:
            qx, scale
        Asymmetric Returns:
            qx, scale, zero_point
        """
        self._validate_quant_input(x)

        if self.qconfig.scheme == "symmetric":
            return self._symmetric_quantize(x, reduce_dims=-1)
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric quantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")

    # ToDo: 当前per head是每个 (B,H) 一个 scale
    # 后续可以加入对比实验：每个 H 一个 scale，不带 B维度，这样量化粒度更粗，可能精度更低，但计算更快。需要在实验中验证两者的效果差异。
    #absmax = x.abs().amax(dim=(0, 2, 3), keepdim=True)
    # scale.shape = [1, H, 1, 1]
    def _quantize_per_head(self, x):
        """
        Per-head linear quantization.

        Expected input:
            x: [B, H, T, D]

        Definition:
            each head block x[b, h, :, :] uses one independent scale.
            For symmetric quantization:
                scale shape = [B, H, 1, 1]
                qx shape    = [B, H, T, D]

        Returns:
            qx, scale
        """
        self._validate_quant_input(x)

        if self.qconfig.scheme == "symmetric":
            return self._symmetric_quantize(x, reduce_dims=(2, 3))
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric quantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")


    def _quantize_per_channel(self, x):
        """
        Per-channel linear quantization.

        Expected input:
            x: [B, H, T, D]

        Definition:
            each channel x[:, :, :, d] uses one independent scale.
            For symmetric quantization:
                scale shape = [1, 1, 1, D]
                qx shape    = [B, H, T, D]

        Returns:
            qx, scale
        """
        self._validate_quant_input(x)

        if self.qconfig.scheme == "symmetric":
            return self._symmetric_quantize(x, reduce_dims=(0, 1, 2))
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric quantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")


    def _quantize_per_tensor(self, x):
        """
        Per-tensor linear quantization.

        Expected input:
            x: [B, H, T, D]

        Definition:
            the whole tensor x uses one independent scale.
            For symmetric quantization:
                scale shape = [1, 1, 1, 1]
                qx shape    = [B, H, T, D]

        Returns:
            qx, scale
        """
        self._validate_quant_input(x)

        if self.qconfig.scheme == "symmetric":
            return self._symmetric_quantize(x, reduce_dims=(0, 1, 2, 3))
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric quantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")

    # 反量化函数
    def dequantize(self, qx, scale):
        """Dequantize a quantized tensor."""
        if self.qconfig.enabled:
            return self._dequantize_impl(qx, scale)
        else:            
            raise ValueError("Dequantization called but quantization is not enabled")
    
    def _dequantize_impl(self, qx, scale):
        """Implementation for dequantizing a quantized tensor."""
        if self.qconfig.granularity == "per_token":
            return self._dequantize_per_token(qx, scale)
        elif self.qconfig.granularity == "per_head":
            return self._dequantize_per_head(qx, scale)
        elif self.qconfig.granularity == "per_channel":
            return self._dequantize_per_channel(qx, scale)
        elif self.qconfig.granularity == "per_tensor":
            return self._dequantize_per_tensor(qx, scale)
        else:
            raise ValueError(f"Unknown quantization granularity: {self.qconfig.granularity}")
    
    def _validate_dequant_input(self, qx, scale):
        if qx.ndim != 4:
            raise ValueError(f"Expected qx to have shape [B, H, T, D], got {tuple(qx.shape)}")

        if scale.ndim != 4:
            raise ValueError(f"Expected scale to have 4 dims, got shape={tuple(scale.shape)}")

        if qx.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"Expected integer qx tensor, got dtype={qx.dtype}")

        if not scale.is_floating_point():
            raise TypeError(f"Expected floating-point scale tensor, got dtype={scale.dtype}")


    def _symmetric_dequantize(self, qx, scale):
        self._validate_dequant_input(qx, scale)
        return qx.to(scale.dtype) * scale


    def _dequantize_per_token(self, qx, scale):
        """
        Per-token linear dequantization.

        Expected input:
            qx:    [B, H, T, D]
            scale: [B, H, T, 1]

        Definition:
            each token vector qx[b, h, t, :] uses one independent scale.

        Symmetric Returns:
            x_hat: [B, H, T, D]
        """
        if self.qconfig.scheme == "symmetric":
            return self._symmetric_dequantize(qx, scale)
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric dequantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")


    def _dequantize_per_head(self, qx, scale):
        """
        Per-head linear dequantization.

        Expected input:
            qx:    [B, H, T, D]
            scale: [B, H, 1, 1]

        Definition:
            each head block qx[b, h, :, :] uses one independent scale.

        Returns:
            x_hat: [B, H, T, D]
        """
        if self.qconfig.scheme == "symmetric":
            return self._symmetric_dequantize(qx, scale)
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric dequantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")


    def _dequantize_per_channel(self, qx, scale):
        """
        Per-channel linear dequantization.

        Expected input:
            qx:    [B, H, T, D]
            scale: [1, 1, 1, D]

        Definition:
            each channel qx[:, :, :, d] uses one independent scale.

        Returns:
            x_hat: [B, H, T, D]
        """
        if self.qconfig.scheme == "symmetric":
            return self._symmetric_dequantize(qx, scale)
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric dequantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")


    def _dequantize_per_tensor(self, qx, scale):
        """
        Per-tensor linear dequantization.

        Expected input:
            qx:    [B, H, T, D]
            scale: [1, 1, 1, 1]

        Definition:
            the whole tensor qx uses one independent scale.

        Returns:
            x_hat: [B, H, T, D]
        """
        if self.qconfig.scheme == "symmetric":
            return self._symmetric_dequantize(qx, scale)
        elif self.qconfig.scheme == "asymmetric":
            raise NotImplementedError("Asymmetric dequantization not implemented yet")
        else:
            raise ValueError(f"Unknown quantization scheme: {self.qconfig.scheme}")



    def debug_self(self):
        print(self.qconfig.qdtype)