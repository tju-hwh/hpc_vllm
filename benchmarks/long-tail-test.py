from vllm import LLM, SamplingParams
from datasets import load_dataset
from tqdm import tqdm

# 加载数据集
dataset = load_dataset("/root/data/lmsys-chat-1m", split="train")
print("第一条数据样例:", dataset[0])
print("数据类型:", type(dataset[0]))
# 初始化vLLM
llm = LLM(model="/root/meta-llama/Llama-2-13b-hf", tensor_parallel_size=2)

# 对话格式化函数
def format_prompt(sample):
    """提取最后一条用户消息作为prompt"""
    conversation = sample["conversation"]
    # 反向查找最后一条user消息
    for turn in reversed(conversation):
        if turn["role"] == "user":
            return turn["content"]
    return ""  # 保底逻辑

# 采样参数（生成直到EOS）
tokenizer = llm.llm_engine.tokenizer.tokenizer
sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.9,
    max_tokens=None,
    stop_token_ids=[tokenizer.eos_token_id],
    ignore_eos=False,
    repetition_penalty=1.1,
    frequency_penalty=0.2,
    presence_penalty=0.2
)

# 批量处理
batch_size = 4
total_samples = len(dataset)
num_batches = (total_samples + batch_size - 1) // batch_size
for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
    start_idx = batch_idx * batch_size
    end_idx = min((batch_idx + 1) * batch_size, total_samples)
    
    # 关键修正：正确提取batch数据
    batch_data = [dataset[i] for i in range(start_idx, end_idx)]
    
    # 生成prompt
    prompts = [format_prompt(sample) for sample in batch_data]
    
    # 过滤空prompt
    valid_prompts = [p for p in prompts if p.strip()]
    if not valid_prompts:
        continue
    
    # 推理
    outputs = llm.generate(valid_prompts, sampling_params)
    
    # 打印结果
    print(f"\nBatch {batch_idx + 1}/{num_batches}:")
    for i, (prompt, output) in enumerate(zip(valid_prompts, outputs)):
        prompt_len = len(prompt)
        generated_len = len(output.outputs[0].text)
        generated_tokens = len(output.outputs[0].token_ids)
        print(f"Sample {i + 1}: Prompt length={prompt_len}, Generated length={generated_len}, Generated tokens={generated_tokens}")
        if output.outputs[0].finish_reason == "stop":
            print("正常结束（遇到EOS）")
        else:
            print("异常结束（可能被截断）")

print("全部处理完成！")