# ComfyUI-FL-VLM

Fill Labs VLM (vision-language model) nodes for ComfyUI. The first backend is **Qwen3-VL**, with the pack structured so additional VLM families can be added without changing the workflow shape.

## Nodes

- **FL VLM Model Loader** (`FL/VLM`) — downloads and loads a Qwen3-VL model. Supports custom Hugging Face model IDs, `bfloat16` / `float16` / `float32` dtype, `sdpa` / `flash_attention_2` / `eager` attention, and optional 8-bit / 4-bit quantization via `bitsandbytes`.
- **FL VLM Image Inference** (`FL/VLM`) — runs a system + user prompt against a single image or a ComfyUI image batch. Outputs the model response and a metadata JSON string.

## Installation

### Via ComfyUI Manager (recommended)

Search for `ComfyUI-FL-VLM` in the Manager and install.

### Manual

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/filliptm/ComfyUI-FL-VLM.git
cd ComfyUI-FL-VLM
pip install -r requirements.txt
```

Then restart ComfyUI.

## Model Storage

Models download into:

```
ComfyUI/models/VLM
```

The folder is registered with ComfyUI's model paths on startup so HF downloads are reused across launches.

## Built-in Model Variants

| Variant | HF ID |
| --- | --- |
| `Qwen3-VL-2B-Instruct` | `Qwen/Qwen3-VL-2B-Instruct` |
| `Qwen3-VL-4B-Instruct` | `Qwen/Qwen3-VL-4B-Instruct` |
| `Qwen3-VL-8B-Instruct` | `Qwen/Qwen3-VL-8B-Instruct` |
| `Qwen3-VL-32B-Instruct` | `Qwen/Qwen3-VL-32B-Instruct` |
| `Qwen3-VL-30B-A3B-Instruct` | `Qwen/Qwen3-VL-30B-A3B-Instruct` |

Set `custom_model_id` on the loader to use any other Qwen3-VL checkpoint.

## Performance Notes

Qwen3-VL can be memory-heavy. Start with a 2B or 4B model and 4-bit/8-bit quantization before moving to larger variants. On high-VRAM NVIDIA GPUs, unquantized `bfloat16` is usually faster than 8-bit or 4-bit quantization — quantization is mainly for fitting larger models into smaller VRAM.

Image size strongly affects speed. The inference node exposes `resize_preset` so the input is resized by Qwen before inference:

| Preset | Approx. budget (16:9) |
| --- | --- |
| `244p_fast` | ~420×224 |
| `360p_balanced` | ~588×336 (default) |
| `480p_detail` | ~840×448 |
| `720p_high` | ~1176×672 |
| `manual_qwen_budget` | uses `min_pixels` and `max_pixels` directly (each multiplied by `28*28`) |

## Batch Modes

- `all_images_one_prompt` — sends every selected image to the model in a single call (one shared response).
- `each_image_separately` — runs the prompt independently for each image and concatenates the labeled responses.

`image_start`, `image_stride`, and `max_images` slice the input batch before inference.

## License

Apache-2.0
