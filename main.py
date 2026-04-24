from __future__ import annotations

import argparse

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load a Qwen3.5 model checkpoint locally with transformers."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id or a local model directory.",
    )
    parser.add_argument(
        "--cache-dir",
        default="./models",
        help="Directory used to cache downloaded model files.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device placement for the loaded model.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["auto", "float32", "float16", "bfloat16"],
        help="Torch dtype used while loading the weights.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only read model files already present on disk or in the local cache.",
    )
    return parser


def resolve_dtype(dtype_name: str) -> torch.dtype | str:
    if dtype_name == "auto":
        return "auto"
    return getattr(torch, dtype_name)


def resolve_device(device_name: str) -> str:
    if device_name != "auto":
        return device_name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    args = build_parser().parse_args()
    dtype = resolve_dtype(args.dtype)
    device = resolve_device(args.device)

    config = AutoConfig.from_pretrained(
        args.model_id,
        cache_dir=args.cache_dir,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    processor = None
    processor_error = None
    try:
        processor = AutoProcessor.from_pretrained(
            args.model_id,
            cache_dir=args.cache_dir,
            trust_remote_code=True,
            local_files_only=args.local_files_only,
        )
    except ImportError as exc:
        processor_error = exc

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        cache_dir=args.cache_dir,
        dtype=dtype,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    model.to(device)
    model.eval()

    if processor is not None:
        text = "Hello, how are you?"
        inputs = processor(text=text, return_tensors="pt").to(device)
        inputs.pop("mm_token_type_ids", None)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50)
        response = processor.decode(outputs[0], skip_special_tokens=True)
        print(f"Input: {text}")
        print(f"Response: {response}")

    print(f"Loaded model: {args.model_id}")
    print(f"Architecture: {config.architectures}")
    print(f"Model type: {config.model_type}")
    print(f"Device: {device}")
    print(f"DType: {model.dtype}")
    print(f"Hidden size: {getattr(config.text_config, 'hidden_size', 'n/a')}")
    print(f"Vision hidden size: {getattr(config.vision_config, 'hidden_size', 'n/a')}")
    if processor is not None:
        print(f"Processor: {processor.__class__.__name__}")
    else:
        print("Processor: unavailable")
        print(f"Processor import note: {processor_error}")


if __name__ == "__main__":
    main()
