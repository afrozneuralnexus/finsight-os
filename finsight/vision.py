"""Optional local vision-language enrichment (Qwen2.5-VL, 4-bit). GPU + requirements-gpu.txt only."""
from __future__ import annotations

import logging
from pathlib import Path

from .config import CFG

logger = logging.getLogger("finsight.vision")

VISION_PROMPT = (
    "Analyze this financial document image. Extract visible chart titles, axis labels, "
    "periods, units, legends, table headers and readable values. Describe trends only "
    "when supported by visible data. Mark uncertain or unreadable values as unclear. "
    "Do not infer missing numbers."
)


class VisionDescriber:
    def __init__(self, model_id: str = CFG.vision_model):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for the local vision model.")
        self.torch = torch
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, quantization_config=q, device_map="auto", torch_dtype=torch.float16)

    def describe(self, image_path: str, max_new_tokens: int = 350) -> str:
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image_path}, {"type": "text", "text": VISION_PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=images, videos=videos,
                                padding=True, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def enrich_records(records: list[dict], describer: VisionDescriber, progress_cb=None) -> int:
    """Append a [VISION ANALYSIS] block to every record that has a page/image render."""
    targets = [r for r in records if r.get("image_path") and Path(r["image_path"]).exists()]
    done = 0
    for i, rec in enumerate(targets, 1):
        try:
            desc = describer.describe(rec["image_path"])
            if desc:
                rec["text"] = (rec.get("text", "") + "\n\n[VISION ANALYSIS]\n" + desc).strip()
                rec["content_type"] = rec.get("content_type", "visual") + "+vision"
                done += 1
        except Exception as e:
            logger.warning("Vision enrichment failed for %s: %s", rec["image_path"], e)
        if progress_cb:
            progress_cb(i / len(targets))
    return done
