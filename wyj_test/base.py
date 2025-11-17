# SPDX-License-Identifier: Apache-2.0

from vllm import LLM, SamplingParams
import time
import numpy as np

def main():
    SEED = 42
    prompts = [
        "Hello, my name is",
    ]
    start = time.time()
    llm = LLM(model="/input0/Qwen/Qwen2.5-7B-Instruct",
              tensor_parallel_size=1,
              enforce_eager=True,
              seed=SEED)
    end = time.time()
    print(f"engine time: {end - start}")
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

    outputs = llm.generate(prompts, sampling_params)


if __name__ == "__main__":
    main()
