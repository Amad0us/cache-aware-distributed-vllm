from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.compute.worker import Worker

import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import EngineConfig, SamplingParams

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "context_len": 4096,
    "max_num_seqs": 256, # 单次调度允许的最大并发序列数
    "max_num_batched_tokens": 8192,
    "kvcache_block_size": 256,
    "prefix_backend": "hash", # 前缀缓存的索引实现方式
    "gpu_memory_utilization": 0.85,
    "num_kvcache_blocks": 0, # KV Cache 物理块数量，通常为 0 时自动计算
    "dtype": "auto",
    "enforce_eager": True, # 强制使用即时执行模式，通常禁用 CUDA Graph
    "torch_compile": False, # 是否启用编译优化
    "compile_mode": "reduce-overhead", # 若启动，则采用降低开销模式
    "compile_dynamic": True, # 编译优化时是否支持动态张量形状
    "pp_layer_counts": None, # 流水线并行（PP）中各阶段分配的模型层数，默认自动划分
    "device_ids": None, # 参与推理的 GPU 编号列表，默认由程序决定
    "nccl_port": 29500, # 程序为NCCL通信初始化配置的端口
    "master_addr": "127.0.0.1", # 分布式通信主节点的IP地址，默认本机
    "master_port": 29500, # 分布式进程组初始化时使用的主节点端口
    "nccl_ifname": "", 	# NCCL使用的网络接口名称，默认留空，由系统自动选择
}


def _load_config(args: argparse.Namespace) -> EngineConfig:
    cfg = dict(DEFAULTS)
    cfg_path = Path(args.config) if args.config else ROOT / "config.yaml"
    if cfg_path.is_file():
        with open(cfg_path, encoding="utf-8") as f:
            for k, v in (yaml.safe_load(f) or {}).items():
                if k in cfg:
                    cfg[k] = v

    if args.cg:
        cfg["enforce_eager"] = False
    if args.compile:
        cfg["torch_compile"] = True

    from src.model_hub import resolve_model_path

    model = resolve_model_path(args.model or cfg["model"])

    pp_layer_counts = cfg["pp_layer_counts"]
    if args.pp_layer_counts is not None:
        pp_layer_counts = [int(x) for x in args.pp_layer_counts.split(",")]
    device_ids = cfg["device_ids"]
    if args.device_ids is not None:
        device_ids = [int(x) for x in args.device_ids.split(",")]

    return EngineConfig(
        model=str(model),
        tp_size=args.tp,
        pp_size=args.pp,
        enforce_eager=cfg["enforce_eager"],
        torch_compile=cfg["torch_compile"],
        compile_mode=cfg["compile_mode"],
        compile_dynamic=cfg["compile_dynamic"],
        pp_layer_counts=pp_layer_counts,
        device_ids=device_ids,
        dtype=cfg["dtype"],
        context_len=cfg["context_len"],
        max_num_seqs=cfg["max_num_seqs"],
        max_num_batched_tokens=cfg["max_num_batched_tokens"],
        kvcache_block_size=cfg["kvcache_block_size"],
        prefix_backend=cfg["prefix_backend"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        num_kvcache_blocks=cfg["num_kvcache_blocks"],
        nccl_port=cfg["nccl_port"],
        master_addr=cfg["master_addr"],
        master_port=cfg["master_port"],
        nccl_ifname=cfg["nccl_ifname"],
    )


def _run_driver(config: EngineConfig, worker: Worker, args: argparse.Namespace) -> None:
    from src import Engine
    from src.control.executor import MultiprocExecutor

    executor = MultiprocExecutor(config, torch.device("cuda:0"), worker.dtype, worker)
    engine = Engine(config, executor=executor)
    try:
        prompt = args.prompt or "Hello, my name is"
        token_ids = engine.tokenizer.encode(prompt)
        sp = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_new_tokens,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        seq = engine.add_request(token_ids, sp)
        while not seq.is_finished:
            engine.step()
        text = engine.tokenizer.decode(seq.token_ids[seq.num_prompt_tokens :])
        print(f"Prompt: {prompt}")
        print(f"Output: {prompt}{text}")
    finally:
        engine.destroy()
        executor.shutdown()


def main() -> None:
    p = argparse.ArgumentParser(description="vllm-v4 torchrun 多机多卡入口")
    p.add_argument("--config", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument(
        "--cg", action="store_true", help="启用 decode piecewise CUDA Graph（覆盖 config）"
    )
    p.add_argument(
        "--compile", action="store_true", help="启用 prefill torch.compile（覆盖 config）"
    )
    p.add_argument(
        "--pp-layer-counts", type=str, default=None, help="不均分 PP 每 stage 层数（如 12,28）"
    )
    p.add_argument("--device-ids", type=str, default=None, help="逗号分隔设备映射（覆盖 config）")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0")) # 当前进程的全局编号
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) # 当前进程在本机上的编号
    # 一般=本机上该进程所对应的的gpu号
    world_size = int(os.environ.get("WORLD_SIZE", "1")) # 所有机器参与推理的总进程数
    # 一般等于所有机器上加起来参与推理的gpu数

    config = _load_config(args)
    tp, pp = config.tp_size, config.pp_size
    if tp * pp != world_size: # 该启动入口没有DP的参与
        raise SystemExit(
            f"tp({tp}) * pp({pp}) = {tp * pp} != WORLD_SIZE({world_size}). "
            f"请用 torchrun --nproc_per_node 等参数对齐。"
        )
    tp_rank = rank % tp # 不同tp_rank之间会发生tp层面的数据传输
    # 同一tp_rank则说明他们在参数层面的拆分位于同一侧
    pp_rank = rank // tp # 不同pp_rank之间会发生pp层面的数据传输
    # 同一pp_rank则说明他们在层数层面的拆分位于同一层
    # 一般会将相对高频率的ALL_Reduce和ALL_Gather
    from src.compute.worker import Worker
    from src.distributed import set_nccl_env
    from src.control.executor import worker_loop

    set_nccl_env(config.nccl_ifname)

    worker = Worker(config, rank, tp_rank, pp_rank, local_rank=local_rank)
    worker.init_environment(init_method="env://")
    worker.initialize()

    try:
        if rank == 0:
            _run_driver(config, worker, args)
        else:
            worker_loop(worker)
    finally:
        worker.destroy_environment()


if __name__ == "__main__":
    main()
