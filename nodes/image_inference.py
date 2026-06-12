import logging
import random
import time

import torch
from comfy.utils import ProgressBar
from comfy_execution.utils import get_executing_context

from ..modules.image_utils import comfy_batch_to_temp_images, compact_json, remove_temp_images


logger = logging.getLogger("FL_VLM")


class FL_VLM_ImageInference:
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("response", "metadata_json")
    FUNCTION = "run"
    CATEGORY = "FL/VLM"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vlm_model": ("FL_VLM_MODEL",),
                "image": ("IMAGE",),
                "system_prompt": (
                    "STRING",
                    {
                        "default": "You are a precise vision-language assistant. Answer only from the provided image content.",
                        "multiline": True,
                    },
                ),
                "prompt": ("STRING", {"default": "Describe the image in detail.", "multiline": True}),
                "batch_mode": (["all_images_one_prompt", "each_image_separately"], {"default": "all_images_one_prompt"}),
                "image_start": ("INT", {"default": 0, "min": 0, "max": 100000}),
                "image_stride": ("INT", {"default": 1, "min": 1, "max": 100000}),
                "max_images": ("INT", {"default": 16, "min": 1, "max": 512}),
                "min_pixels": (
                    "INT",
                    {
                        "default": 64,
                        "min": 64,
                        "max": 4096,
                        "tooltip": "Qwen visual token budget lower bound. Internally multiplied by 28*28.",
                    },
                ),
                "max_pixels": (
                    "INT",
                    {
                        "default": 256,
                        "min": 64,
                        "max": 8192,
                        "tooltip": "Qwen visual token budget upper bound for manual_qwen_budget. Internally multiplied by 28*28.",
                    },
                ),
                "max_new_tokens": ("INT", {"default": 512, "min": 1, "max": 8192}),
                "do_sample": ("BOOLEAN", {"default": False}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 5.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "top_k": ("INT", {"default": 50, "min": 0, "max": 500}),
                "repetition_penalty": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.01}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "cleanup_temp_images": ("BOOLEAN", {"default": True}),
                "resize_preset": (
                    ["360p_balanced", "244p_fast", "480p_detail", "720p_high", "manual_qwen_budget"],
                    {
                        "default": "360p_balanced",
                        "tooltip": "Controls Qwen's image resize budget before inference. Existing min_pixels/max_pixels are only used by manual_qwen_budget.",
                    },
                ),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(
        self,
        vlm_model,
        image,
        system_prompt,
        prompt,
        batch_mode,
        image_start,
        image_stride,
        max_images,
        resize_preset,
        min_pixels,
        max_pixels,
        max_new_tokens,
        do_sample,
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        seed,
        cleanup_temp_images,
        unique_id=None,
    ):
        if not vlm_model or vlm_model.get("backend") != "qwen3_vl":
            raise ValueError("FL VLM Image Inference currently requires a Qwen3-VL model from FL VLM Model Loader.")

        node_id = self._node_id(unique_id)
        total_steps = self._stage_total(batch_mode, max_images, max_new_tokens)
        progress = _VLMProgress(node_id=node_id, pbar=ProgressBar(total_steps), total=total_steps)
        progress.emit("Starting", "Preparing image selection and generation settings.", value=0, force=True)

        if seed >= 0:
            random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        total_images = int(image.shape[0])
        selected_indexes = list(range(image_start, total_images, image_stride))[:max_images]
        if not selected_indexes:
            raise ValueError("No images selected. Check image_start, image_stride, and max_images.")

        selected = image[selected_indexes]
        image_shape = tuple(int(v) for v in selected.shape)
        image_count = int(selected.shape[0])
        image_height = int(selected.shape[1])
        image_width = int(selected.shape[2])
        original_pixels_each = image_height * image_width
        pixel_budget = self._resolve_pixel_budget(resize_preset, min_pixels, max_pixels)
        effective_min_pixels = pixel_budget["min_pixels"]
        effective_max_pixels = pixel_budget["max_pixels"]

        progress.step(
            "Images Selected",
            (
                f"{image_count} image(s), {image_width}x{image_height}; "
                f"{original_pixels_each:,} px each; Qwen max budget {effective_max_pixels:,} px."
            ),
            extra={
                "image_count": image_count,
                "image_width": image_width,
                "image_height": image_height,
                "selected_indexes": selected_indexes,
                "effective_min_pixels": effective_min_pixels,
                "effective_max_pixels": effective_max_pixels,
                "resize_preset": resize_preset,
            },
        )

        temp_paths = comfy_batch_to_temp_images(selected)
        progress.step("Temp Images", f"Wrote {len(temp_paths)} temporary image file(s) for Qwen processing.")

        try:
            if batch_mode == "each_image_separately":
                responses = []
                for idx, path in zip(selected_indexes, temp_paths):
                    progress.emit("Image Inference", f"Running image {idx}.", force=True)
                    response = self._run_single_prompt(
                        vlm_model=vlm_model,
                        image_paths=[path],
                        system_prompt=system_prompt,
                        prompt=prompt,
                        min_pixels=effective_min_pixels,
                        max_pixels=effective_max_pixels,
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        progress=progress,
                    )
                    responses.append({"image_index": idx, "response": response})
                    progress.step("Image Complete", f"Image {idx} response length: {len(response)} characters.")

                response_text = "\n\n".join([f"[image {item['image_index']}]\n{item['response']}" for item in responses])
                metadata = {
                    "backend": vlm_model.get("backend"),
                    "model_id": vlm_model.get("model_id"),
                    "batch_mode": batch_mode,
                    "selected_indexes": selected_indexes,
                    "image_shape": image_shape,
                    "vision": {
                        "original_pixels_each": original_pixels_each,
                        "resize_preset": resize_preset,
                        "min_pixels": effective_min_pixels,
                        "max_pixels": effective_max_pixels,
                        "max_pixels_units": pixel_budget["max_units"],
                    },
                    "responses": responses,
                }
                metadata_json = compact_json(metadata)
                progress.finish("Done", f"Completed {len(responses)} image inference call(s).")
                return {"ui": {"text": [response_text, metadata_json]}, "result": (response_text, metadata_json)}

            response = self._run_single_prompt(
                vlm_model=vlm_model,
                image_paths=temp_paths,
                system_prompt=system_prompt,
                prompt=prompt,
                min_pixels=effective_min_pixels,
                max_pixels=effective_max_pixels,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                progress=progress,
            )
            progress.step("Inference Complete", f"Response length: {len(response)} characters.")

            metadata = {
                "backend": vlm_model.get("backend"),
                "model_id": vlm_model.get("model_id"),
                "batch_mode": batch_mode,
                "selected_indexes": selected_indexes,
                "image_count": len(selected_indexes),
                "image_shape": image_shape,
                "generation": {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "repetition_penalty": repetition_penalty,
                },
                "vision": {
                    "original_pixels_each": original_pixels_each,
                    "resize_preset": resize_preset,
                    "min_pixels": effective_min_pixels,
                    "max_pixels": effective_max_pixels,
                    "max_pixels_units": pixel_budget["max_units"],
                },
            }
            metadata_json = compact_json(metadata)
            progress.finish("Done", "Completed VLM inference.")
            return {"ui": {"text": [response, metadata_json]}, "result": (response, metadata_json)}

        finally:
            if cleanup_temp_images:
                remove_temp_images(temp_paths)
                progress.emit("Cleanup", f"Removed {len(temp_paths)} temporary image file(s).", extra={"status": "done"})

    def _run_single_prompt(
        self,
        vlm_model,
        image_paths,
        system_prompt,
        prompt,
        min_pixels,
        max_pixels,
        max_new_tokens,
        do_sample,
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        progress,
    ):
        try:
            from qwen_vl_utils import process_vision_info
        except Exception as e:
            raise RuntimeError(
                "qwen-vl-utils is required for FL VLM Image Inference. "
                "Install this pack's requirements.txt, then restart ComfyUI."
            ) from e

        model = vlm_model["model"]
        processor = vlm_model["processor"]
        started = time.monotonic()

        content = []
        for path in image_paths:
            content.append(
                {
                    "type": "image",
                    "image": f"file://{path.resolve().as_posix()}",
                    "min_pixels": min_pixels,
                    "max_pixels": max_pixels,
                }
            )
        content.append({"type": "text", "text": prompt})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        progress.step("Prompt Built", f"{len(image_paths)} image(s), prompt length {len(prompt)} characters.")
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        progress.step("Template", f"Chat template length: {len(text)} characters.")
        image_inputs, video_inputs = process_vision_info(messages)
        progress.step("Vision Prep", f"Qwen vision processor received {len(image_inputs or [])} image input(s).")

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)

        input_ids = inputs.get("input_ids", None)
        input_token_count = int(input_ids.shape[-1]) if input_ids is not None else None
        pixel_values = inputs.get("pixel_values", None)
        pixel_shape = tuple(int(v) for v in pixel_values.shape) if pixel_values is not None else None
        progress.step(
            "Model Inputs",
            f"Input tokens: {input_token_count if input_token_count is not None else 'unknown'}; pixel tensor: {pixel_shape or 'unknown'}.",
            extra={"input_token_count": input_token_count, "pixel_shape": pixel_shape},
        )

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
        }
        if do_sample:
            generation_kwargs.update(
                {
                    "temperature": max(temperature, 1e-5),
                    "top_p": top_p,
                    "top_k": top_k,
                }
            )

        token_progress = _TokenProgress(progress, max_new_tokens)
        stopping_criteria = token_progress.criteria()
        if stopping_criteria is not None:
            generation_kwargs["stopping_criteria"] = stopping_criteria

        progress.emit("Generate", f"Generating up to {max_new_tokens} token(s).", force=True)
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **generation_kwargs)

        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        generated_token_count = int(generated_ids_trimmed[0].shape[-1]) if generated_ids_trimmed else 0
        token_progress.finish(generated_token_count)
        progress.step("Decode", "Decoding generated tokens.")
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        elapsed = time.monotonic() - started
        progress.step(
            "Decoded",
            f"Generated {generated_token_count} token(s) in {elapsed:.1f}s.",
            extra={"generated_token_count": generated_token_count, "elapsed_seconds": round(elapsed, 3)},
        )
        return output_text[0]

    @staticmethod
    def _node_id(unique_id):
        if unique_id is not None:
            return str(unique_id)
        context = get_executing_context()
        if context is not None:
            return str(context.node_id)
        return None

    @staticmethod
    def _stage_total(batch_mode, max_images, max_new_tokens):
        base = 8
        per_call = 7 + max(1, int(max_new_tokens))
        if batch_mode == "each_image_separately":
            return base + max(1, int(max_images)) * per_call
        return base + per_call

    @staticmethod
    def _resolve_pixel_budget(resize_preset, min_pixels, max_pixels):
        presets = {
            "244p_fast": (64, 128),
            "360p_balanced": (64, 256),
            "480p_detail": (128, 512),
            "720p_high": (256, 1024),
        }
        if resize_preset in presets:
            min_units, max_units = presets[resize_preset]
        else:
            min_units, max_units = int(min_pixels), int(max_pixels)
        max_units = max(min_units, max_units)
        return {
            "min_units": min_units,
            "max_units": max_units,
            "min_pixels": min_units * 28 * 28,
            "max_pixels": max_units * 28 * 28,
        }


class _VLMProgress:
    def __init__(self, node_id, pbar, total):
        self.node_id = node_id
        self.pbar = pbar
        self.total = max(1, int(total))
        self.value = 0
        self.logs = []
        self.started = time.monotonic()
        self._last_event_at = 0.0

    def step(self, stage, message, extra=None):
        self.value = min(self.total, self.value + 1)
        self.pbar.update_absolute(self.value, self.total)
        self.emit(stage, message, value=self.value, extra=extra, force=True)

    def emit(self, stage, message, value=None, extra=None, force=False):
        if value is None:
            value = self.value
        elapsed = time.monotonic() - self.started
        entry = {"stage": stage, "message": message, "elapsed": round(elapsed, 1)}
        self.logs.append(entry)
        self.logs = self.logs[-10:]

        now = time.monotonic()
        if not force and now - self._last_event_at < 0.2:
            return
        self._last_event_at = now

        payload = {
            "node": self.node_id,
            "status": "running",
            "stage": stage,
            "message": message,
            "value": min(self.total, int(value)),
            "max": self.total,
            "elapsed": round(elapsed, 1),
            "logs": self.logs,
        }
        if extra:
            payload.update(extra)
        self._send(payload)

    def finish(self, stage, message):
        self.value = self.total
        self.pbar.update_absolute(self.total, self.total)
        self.emit(stage, message, value=self.total, extra={"status": "done"}, force=True)

    def _send(self, payload):
        if self.node_id is None:
            return
        try:
            from server import PromptServer

            PromptServer.instance.send_sync("fl_vlm_progress", payload)
        except Exception as e:
            logger.debug("FL VLM progress event failed: %s", e)

    def token_update(self, base_value, current_tokens, max_tokens):
        current_tokens = min(max(0, int(current_tokens)), max(1, int(max_tokens)))
        absolute = min(self.total, base_value + current_tokens)
        self.pbar.update_absolute(absolute, self.total)
        return absolute


class _TokenProgress:
    def __init__(self, progress, max_new_tokens):
        self.progress = progress
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.base_value = progress.value
        self.initial_length = None
        self.current = 0
        self._last_emit = 0.0

    def criteria(self):
        try:
            from transformers import StoppingCriteria, StoppingCriteriaList
        except Exception:
            return None

        tracker = self

        class TokenProgressCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                tracker.update(int(input_ids.shape[-1]))
                return False

        return StoppingCriteriaList([TokenProgressCriteria()])

    def update(self, sequence_length):
        if self.initial_length is None:
            self.initial_length = sequence_length
            generated = 0
        else:
            generated = max(0, sequence_length - self.initial_length)
        self.current = min(self.max_new_tokens, generated)
        absolute = self.progress.token_update(self.base_value, self.current, self.max_new_tokens)

        now = time.monotonic()
        if now - self._last_emit < 0.35 and self.current < self.max_new_tokens:
            return
        self._last_emit = now
        self.progress.emit(
            "Generate",
            f"Generated token step {self.current} / {self.max_new_tokens}.",
            value=absolute,
            extra={"generated_tokens": self.current, "max_new_tokens": self.max_new_tokens},
        )

    def finish(self, generated_token_count):
        self.current = min(self.max_new_tokens, max(self.current, int(generated_token_count)))
        absolute = self.progress.token_update(self.base_value, self.current, self.max_new_tokens)
        self.progress.value = max(self.progress.value, absolute)
        self.progress.emit(
            "Generate",
            f"Generation finished with {generated_token_count} output token(s).",
            value=absolute,
            extra={"generated_tokens": self.current, "max_new_tokens": self.max_new_tokens},
            force=True,
        )
