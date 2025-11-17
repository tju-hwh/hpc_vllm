# continuous_batching_test.py
import time
from vllm import LLM, SamplingParams

# 创建两个有明显长度差异的prompt
prompts = [
    "请解释一下量子计算的基本原理",  # 较长prompt
    "1+1=?"  # 很短prompt
]

# 创建采样参数
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=100)

def main():
    # 初始化LLM，启用tensor并行(如果需要)
    llm = LLM(model="/root/meta-llama/Llama-2-7b-hf", enforce_eager=True, tensor_parallel_size=1)
    
    print("开始连续批处理测试...")
    
    
    start_time = time.time()
    
    # 使用generate触发continuous batching
    outputs = llm.generate(prompts, sampling_params)
    
    end_time = time.time()
    print(f"生成完成，耗时: {end_time - start_time:.2f}秒")
    
    for i, output in enumerate(outputs):
        print(f"\n结果 {i+1}:")
        print(f"Prompt: {output.prompt!r}")
        print(f"Generated: {output.outputs[0].text!r}")
        

if __name__ == "__main__":
    main()