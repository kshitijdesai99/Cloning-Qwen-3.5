# Qwen3.5-2B in PyTorch

I reimplemented the text and vision components of Qwen3.5-2B to study how the model generates a response from a text prompt or an image. The implementation loads the original pretrained weights.

## Checking the implementation

Run `uv sync` and then `uv run python infer_hf.py` to download the reference model into `./models` and generate a response to `query.txt`.

- `uv run python verify_text.py` compares next-token scores with Hugging Face Transformers for a text prompt.
- `uv run python verify_full.py --image` runs the same comparison with a generated test image and a prompt.
- `uv run python verify_cache.py` compares generated tokens and execution time with and without caching.

The first two checks report differences in the scores each implementation assigns to possible next tokens. The cache check tests whether reusing earlier computations changes the generated sequence.
