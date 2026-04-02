import argparse
import sys
from utils.parse import load_yaml
from quant.config import QuantizationConfig
from quant.quantizer import Quantizer
import torch
def parse_args():
    parser = argparse.ArgumentParser(description="Run evaluation with quantized KV cache")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to evaluation config YAML file",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    model_cfg = cfg["model"]
    quant_cfg = cfg["quant"]
    eval_cfg = cfg["eval"]

    # Debug:
    # print(model_cfg)
    # print(quant_cfg)
    # print(eval_cfg)


    k_cfg = quant_cfg["k"]
    v_cfg = quant_cfg["v"]
    k_qconfig = QuantizationConfig(
        enabled=k_cfg["enabled"],
        qdtype=k_cfg["qdtype"],
        granularity=k_cfg["granularity"],
        scheme=k_cfg["scheme"],
    )
    v_qconfig = QuantizationConfig(
        enabled=v_cfg["enabled"],
        qdtype=v_cfg["qdtype"],
        granularity=v_cfg["granularity"],
        scheme=v_cfg["scheme"],
    )

    #debug
    # print(f"K quant config: {k_qconfig.__dict__}")
    # print(f"V quant config: {v_qconfig.__dict__}")
    # model = build_model(model_cfg)

    k = torch.tensor(
        [[[
            [1.0, -1.0, 0.5, -0.5],
            [2.0, -2.0, 1.0, -1.0],
        ]]],
        dtype=torch.float32
    )
    v = torch.tensor(
        [[[
            [0.25, -0.25, 0.75, -0.75],
            [-3.0, 3.0, -1.5, 1.5],
        ]]],
        dtype=torch.float32
    )
    #debug
    Quantizer(k_qconfig).debug_self()

    k_quantizer = Quantizer(k_qconfig)
    v_quantizer = Quantizer(v_qconfig)

    k_qx, k_scale = k_quantizer.quantize(k)
    v_qx, v_scale = v_quantizer.quantize(v)

    # debug 
    # print(v_qx)
    # print(v_scale)


    dequant_kx = k_quantizer.dequantize(k_qx, k_scale)
    dequant_vx = v_quantizer.dequantize(v_qx, v_scale)
    
    # print("Original k:")
    # print(k)
    # print("Original v:")
    # print(v)
    # print("Dequantized K:")
    # print(dequant_kx)
    # print("Dequantized V:")
    # print(dequant_vx)

    # mse_k = torch.mean((k - dequant_kx) ** 2).item()
    # print(f"MSE for K quantization: {mse_k:.6f}")

    # mse_v = torch.mean((v - dequant_vx) ** 2).item()
    # print(f"MSE for V quantization: {mse_v:.6f}")

    # kv_cache_manager = KVCacheManager(
    #     k_quantizer=k_quantizer,
    #     v_quantizer=v_quantizer,
    #     cache_config=cfg.get("cache", {})
    # )

    # attach_quantized_kv_cache(model, kv_cache_manager)

    # run_evaluation(model=model, eval_config=eval_cfg)

if __name__ == "__main__":
    main()