from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoTokenizer

from qwen3_5 import Qwen3_5ForCausalLM
from qwen3_5.cache import HybridCache
from qwen3_5.config import Qwen3_5Config
from qwen3_5.weights import load_text_state_dict

MODEL_ID = "Qwen/Qwen3.5-2B"
CACHE_DIR = "./models"
SNAPSHOT_DIR = "./models/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
QUERY_FILE = "query.txt"


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def greedy_generate(
    model: Qwen3_5ForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 256,
    eos_token_id: int = 248044,
) -> torch.Tensor:
    cache = HybridCache()
    logits = model(input_ids, cache=cache)
    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = torch.cat([input_ids, next_token], dim=1)

    for _ in range(max_new_tokens - 1):
        if next_token.item() == eos_token_id:
            break
        logits = model(next_token, cache=cache)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)

    return generated


def main() -> None:
    # 2 - Lets read the user query from file
    with open(QUERY_FILE) as f:
        query = f.read().strip()

    # 3 - smart way to allocate accelerator for inference
    device = resolve_device()

    # 4 - Lets load the tokenizer - This is the pretrained Qwen vocab
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, cache_dir=CACHE_DIR, trust_remote_code=True
    )

    # 5 - Lets load the model snapshot into cpu ram
    snapshot = Path(SNAPSHOT_DIR)

    config = Qwen3_5Config.from_json(snapshot / "config.json").text_config

    # 7 - 
    model = Qwen3_5ForCausalLM(config)
    state_dict = load_text_state_dict(snapshot)
    model.load_state_dict(state_dict, strict=True)
    model.to(torch.bfloat16).to(device).eval()

    messages = [{"role": "user", "content": query}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)

    with torch.no_grad():
        output_ids = greedy_generate(model, input_ids, eos_token_id=config.eos_token_id)

    new_tokens = output_ids[0][input_ids.shape[-1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print(f"Query: {query}")
    print(f"Response: {response}")


if __name__ == "__main__":
    # 1 - Starts here
    main()
