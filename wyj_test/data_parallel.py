# SPDX-License-Identifier: Apache-2.0
"""
Usage:
Single node:
    python examples/offline_inference/data_parallel.py \
            --model="ibm-research/PowerMoE-3b" \
            --dp-size=2 \
            --tp-size=2

Multi-node:
    Node 0 (assume the node has ip of 10.99.48.128):
            python examples/offline_inference/data_parallel.py \
                    --model="ibm-research/PowerMoE-3b" \
                    --dp-size=2 \
                    --tp-size=2 \
                    --node-size=2 \
                    --node-rank=0 \
                    --master-addr=10.99.48.128 \
                    --master-port=13345
    Node 1:
            python examples/offline_inference/data_parallel.py \
                    --model="ibm-research/PowerMoE-3b" \
                    --dp-size=2 \
                    --tp-size=2 \
                    --node-size=2 \
                    --node-rank=1 \
                    --master-addr=10.99.48.128 \
                    --master-port=13345
"""
import os
import time
from time import sleep
from datasets import load_dataset
from vllm import LLM, SamplingParams
from vllm.utils import get_open_port
import torch
import torch.distributed as dist
import math


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Data Parallel Inference")
    parser.add_argument("--model",
                        type=str,
                        default="/input0/Qwen/Qwen2.5-7B-Instruct",
                        help="Model name or path")
    parser.add_argument("--dp-size",
                        type=int,
                        default=2,
                        help="Data parallel size")
    parser.add_argument("--tp-size",
                        type=int,
                        default=1,
                        help="Tensor parallel size")
    parser.add_argument("--node-size",
                        type=int,
                        default=1,
                        help="Total number of nodes")
    parser.add_argument("--node-rank",
                        type=int,
                        default=0,
                        help="Rank of the current node")
    parser.add_argument("--master-addr",
                        type=str,
                        default="",
                        help="Master node IP address")
    parser.add_argument("--master-port",
                        type=int,
                        default=0,
                        help="Master node port")
    return parser.parse_args()

def format_prompt(sample):
    """提取最后一条用户消息作为prompt"""
    conversation = sample["conversation"]
    # 反向查找最后一条user消息
    for turn in reversed(conversation):
        if turn["role"] == "user":
            return turn["content"]
    return ""  # 保底逻辑

def gather_longtail_samples(longtail_samples, max_length):
    """
    使用 `nccl` 后端，支持 GPU 张量的 all_gather
    参数:
        longtail_samples: 当前进程的样本列表（CPU）
        max_length: 所有进程的样本总长度（默认32）
    返回:
        合并后的完整列表（长度=max_length）
    """
    # 确保当前进程有 GPU 设备
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    
    # 填充当前进程的样本到 max_length（用 -1 填充）
    padded_samples = longtail_samples + [-1] * (max_length - len(longtail_samples))
    # 将数据移到 GPU 并转为 tensor
    tensor = torch.tensor(padded_samples, dtype=torch.int32, device = device)
    # 收集所有进程的 padded tensor
    gathered_tensors = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered_tensors, tensor)
    # 合并所有数据（去掉填充的 -1）
    all_samples = []
    for t in gathered_tensors:
        samples = t.cpu().tolist()  # 移回 CPU
        all_samples.extend([x for x in samples if x != -1])
    return all_samples

def main(model, dp_size, local_dp_rank, global_dp_rank, dp_master_ip,
         dp_master_port, GPUs_per_dp_rank):
    os.environ["VLLM_DP_RANK"] = str(global_dp_rank)
    os.environ["VLLM_DP_RANK_LOCAL"] = str(local_dp_rank)
    os.environ["VLLM_DP_SIZE"] = str(dp_size)
    os.environ["VLLM_DP_MASTER_IP"] = dp_master_ip
    os.environ["VLLM_DP_MASTER_PORT"] = str(12336)
    os.environ["MASTER_ADDR"] = dp_master_ip
    os.environ["MASTER_PORT"] = str(12335)
    dist.init_process_group(
        backend="nccl",
        rank=global_dp_rank,
        world_size=dp_size
    )
    torch.cuda.set_device(local_dp_rank)
    # CUDA_VISIBLE_DEVICES for each DP rank is set automatically inside the
    # engine processes.

    SEED = 42

    # Create an LLM.
    llm = LLM(model=model,
              tensor_parallel_size=GPUs_per_dp_rank,
              enforce_eager=True,
              seed=SEED)
    
    tokenizer = llm.llm_engine.tokenizer.tokenizer
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.9,
        max_tokens=8192,
        stop_token_ids=[tokenizer.eos_token_id],
        ignore_eos=False,
        repetition_penalty=1.1,
        frequency_penalty=0.2,
        presence_penalty=0.2,
        seed=SEED
    )
    # sampling_params = SamplingParams(
    #     temperature=0.9,
    #     top_p=0.9,
    #     max_tokens=8192,
    #     stop_token_ids=[tokenizer.eos_token_id],
    #     ignore_eos=False,
    #     seed=SEED
    # )

    dataset = load_dataset("/openbayes/home/data/lmsys-chat-1m", split="train")
    # dataset = load_dataset("/openbayes/home/data/gsm8k", split="train")
    prompts_per_dpgroup = 256
    num_steps = 12
    redundancy_num = 4
    # total_samples = prompts_per_dpgroup * dp_size * num_epochs
    # redundancy_rate = 0.1
    # redundancy_num = math.ceil(total_samples * redundancy_rate)
    longtail_samples = []

    for batch_idx in range(num_steps):
        start = global_dp_rank * prompts_per_dpgroup + batch_idx * prompts_per_dpgroup * dp_size
        end = start + prompts_per_dpgroup
        print(f"Rank {global_dp_rank} --- start {start}, end {end}")
        # 计算每个DP组应该分配的冗余样本数
        # redundancy_per_group = redundancy_num // dp_size  # 每个DP组的基础分配数
        # remaining_redundancy = redundancy_num % dp_size   # 剩余的样本数需要额外分配给前几个DP组
        # extra = 1 if global_dp_rank < remaining_redundancy else 0
        # current_group_redundancy = redundancy_per_group + extra

        batch_data = [dataset[i] for i in range(start, end)]
        prompts = [format_prompt(sample) for sample in batch_data]
        start_time = time.time()
        outputs = llm.generate(prompts, sampling_params)
        end_time = time.time()
        print(f"Rank {global_dp_rank}, Batch {batch_idx}: execute time={end_time-start_time}")
        for i, output in enumerate(outputs):
            if hasattr(output, 'longtail_level'):
                request_id = int(output.request_id)
                sample_id = i + start
                longtail_level = output.longtail_level
                longtail_samples.append(sample_id)
                print(f"{request_id} -> {sample_id}")
                continue
            request_id = output.request_id
            generated_tokens = len(output.outputs[0].token_ids)
            print(f"Rank {global_dp_rank} --- Sample {i + start} --- request_id {request_id}: Generated tokens={generated_tokens}")
        dist.barrier()
        if global_dp_rank == 0:
            print(f"Batch {batch_idx} completed by all ranks.")
    
    full_samples = gather_longtail_samples(longtail_samples, max_length=16)
    # full_samples = [0, 3, 25, 41, 63, 69, 12, 16, 31, 32, 36, 52, 56, 59, 76, 79]
    # full_samples = [32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47]
    print(f"full_samples: {full_samples}.")
    samples_per_rank = len(full_samples) // dp_size
    start_idx = global_dp_rank * samples_per_rank
    end_idx = start_idx + samples_per_rank
    longtail_batch_data = [dataset[i] for i in full_samples[start_idx:end_idx]]
    prompts = [format_prompt(sample) for sample in longtail_batch_data]
    start_time = time.time()
    longtail_outputs = llm.generate(prompts, sampling_params)
    end_time = time.time()
    print(f"Rank {global_dp_rank}, Batch {num_steps}: execute time={end_time-start_time}")
    for i, output in enumerate(longtail_outputs):
        request_id = output.request_id
        generated_tokens = len(output.outputs[0].token_ids)
        print(f"Rank {global_dp_rank} --- Sample {i + start_idx} --- request_id {request_id}: Generated tokens={generated_tokens}")
    dist.barrier()
    if global_dp_rank == 0:
            print(f"Batch {num_steps} completed by all ranks.")
    sleep(1)


if __name__ == "__main__":

    args = parse_args()

    dp_size = args.dp_size
    tp_size = args.tp_size
    node_size = args.node_size
    node_rank = args.node_rank

    if node_size == 1:
        dp_master_ip = "127.0.0.1"
        dp_master_port = get_open_port()
    else:
        dp_master_ip = args.master_addr
        dp_master_port = args.master_port

    assert dp_size % node_size == 0, "dp_size should be divisible by node_size"
    dp_per_node = dp_size // node_size

    from multiprocessing import Process

    procs = []
    for local_dp_rank, global_dp_rank in enumerate(
            range(node_rank * dp_per_node, (node_rank + 1) * dp_per_node)):
        proc = Process(target=main,
                       args=(args.model, dp_size, local_dp_rank,
                             global_dp_rank, dp_master_ip, dp_master_port,
                             tp_size))
        proc.start()
        procs.append(proc)
    exit_code = 0
    for proc in procs:
        proc.join(timeout=3000)
        if proc.exitcode is None:
            print(f"Killing process {proc.pid} that "
                  f"didn't stop within 50 minutes.")
            proc.kill()
            exit_code = 1
        elif proc.exitcode:
            exit_code = proc.exitcode

    exit(exit_code)
