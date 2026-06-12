from .model_loader import FL_VLM_ModelLoader
from .image_inference import FL_VLM_ImageInference


NODE_CLASS_MAPPINGS = {
    "FL_VLM_ModelLoader": FL_VLM_ModelLoader,
    "FL_VLM_ImageInference": FL_VLM_ImageInference,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FL_VLM_ModelLoader": "FL VLM Model Loader",
    "FL_VLM_ImageInference": "FL VLM Image Inference",
}
