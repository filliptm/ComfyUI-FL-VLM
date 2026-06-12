import logging

from comfy.utils import ProgressBar

from ..modules.loader import load_vlm
from ..modules.model_registry import (
    attention_options,
    device_map_options,
    dtype_options,
    model_names,
    resolve_model_id,
)


logger = logging.getLogger("FL_VLM")


class FL_VLM_ModelLoader:
    RETURN_TYPES = ("FL_VLM_MODEL",)
    RETURN_NAMES = ("vlm_model",)
    FUNCTION = "load_model"
    CATEGORY = "FL/VLM"

    @classmethod
    def INPUT_TYPES(cls):
        names = model_names()
        return {
            "required": {
                "model_variant": (names, {"default": "Qwen3-VL-4B-Instruct" if "Qwen3-VL-4B-Instruct" in names else names[0]}),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "quantization": (["none", "8bit", "4bit"], {"default": "none"}),
                "dtype": (dtype_options(), {"default": "bfloat16" if "bfloat16" in dtype_options() else "auto"}),
                "attention": (attention_options(), {"default": "sdpa"}),
                "device_map": (device_map_options(), {"default": "auto"}),
                "force_reload": ("BOOLEAN", {"default": False}),
            }
        }

    def load_model(self, model_variant, custom_model_id, quantization, dtype, attention, device_map, force_reload):
        model_id = resolve_model_id(model_variant, custom_model_id)
        logger.info("Loading FL VLM model: %s", model_id)
        pbar = ProgressBar(2)
        pbar.update(1)

        model_bundle = load_vlm(
            model_id=model_id,
            dtype=dtype,
            quantization=quantization,
            attention=attention,
            device_map=device_map,
            force_reload=force_reload,
        )

        pbar.update(1)
        return (model_bundle,)
