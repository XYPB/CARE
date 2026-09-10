from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .evidence import mask_confidence, sigmoid
from .parsing import has_required_format, parse_entities, parse_reasoned_answer
from .schemas import AnswerRecord, EvidenceRecord, MaskRecord


ENTITY_SYSTEM_PROMPT = """You are a medical VQA assistant. Use the main image to propose medically relevant regions of interest. Answer concisely and medically accurately, but do not answer the medical question itself."""
EGVQA_SYSTEM_PROMPT = """You are a medical VQA assistant. Use the main image and any extra region clue images below to answer the question. There are three types of region clues: 1) Binary ROI mask; 2) Zoom-in view of ROI; 3) Global mask. The region clue is only a hint proposed by another assistant: trust it when it agrees with the image and its confidence is high, otherwise disregard it. Answer concisely and medically accurately."""
COORDINATION_SYSTEM_PROMPT = """You are a medical VQA assistant. \nUse the main image and user question to decide which type of visual clue to use. You have access to three types of visual clue: {mask, zoom_in, global}.\n Binary ROI mask provides precise location of the ROI, Zoom-in view provides detailed appearance of the ROI, and Global mask provides a global view of the image. Choose the most appropriate visual clue based on the question and image content. Do not answer the question directly."""


def _image_data_url(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


class OpenAICompatibleClient:
    """Dependency-free client for OpenAI-compatible chat-completion endpoints."""

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY", timeout: int = 120, retries: int = 3):
        self.model = model
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.retries = max(1, retries)

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.0, max_tokens: int = 2048) -> str:
        key = os.getenv(self.api_key_env)
        if not key:
            raise RuntimeError(f"Missing API credential in {self.api_key_env}")
        token_field = "max_completion_tokens" if self.model.casefold().startswith("gpt-5") else "max_tokens"
        payload = {"model": self.model, "messages": messages, token_field: max_tokens}
        if not self.model.casefold().startswith("gpt-5"):
            payload["temperature"] = temperature
        last_error: Exception | None = None
        for attempt in range(self.retries):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read())
                content = body["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise KeyError("choices[0].message.content")
                return content
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
                last_error = error
                if attempt + 1 < self.retries:
                    time.sleep(min(2**attempt, 4))
        raise RuntimeError(f"Chat request failed after {self.retries} attempts: {last_error}")


def _image_content(images: Sequence[str]) -> list[dict[str, Any]]:
    if not images:
        raise ValueError("At least one image is required")
    return [{"type": "image_url", "image_url": {"url": _image_data_url(path)}} for path in images]


def _wire_mode(mode: str) -> str:
    return "zoom_in" if mode == "zoom" else mode


def _parse_mode(response: str, available_modes: Sequence[str]) -> str | None:
    normalized = response.casefold().replace("-", "_")
    if re.search(r"\bzoom_in\b", normalized) and "zoom" in available_modes:
        return "zoom"
    for mode in available_modes:
        if re.search(rf"\b{re.escape(mode)}\b", normalized):
            return mode
    return None


class ChatEntityProposer:
    def __init__(self, client: OpenAICompatibleClient):
        self.client = client

    def propose(self, images: Sequence[str], question: str) -> Sequence[str]:
        template = (
            f"{question}\nReply with exactly <think>reasoning</think><answer>[SIZE, POSITION, NAME],...</answer>. "
            "Use one to five medically relevant ROIs. SIZE is one of very tiny size, tiny size, small size, medium size, "
            "large size, or very large size; POSITION is one of upper, lower, left, right, center, upper left, upper right, "
            "lower left, or lower right. Do not answer the medical question directly."
        )
        response = self.client.chat([
            {"role": "system", "content": ENTITY_SYSTEM_PROMPT},
            {"role": "user", "content": _image_content(images) + [{"type": "text", "text": template}]},
        ])
        if not has_required_format(response):
            raise ValueError("Entity proposer did not return the required tags")
        return parse_entities(response)


class ChatEvidenceVQA:
    def __init__(self, client: OpenAICompatibleClient):
        self.client = client

    def answer(self, evidence: EvidenceRecord, question: str) -> AnswerRecord:
        token = {"global": "<Global>", "mask": "<Mask>", "zoom": "<Zoom>"}[evidence.mode]
        content = _image_content((evidence.image,))
        content.append({"type": "text", "text": f"Clue Mode: {token}"})
        if evidence.mode == "global" and evidence.auxiliary_images:
            content.extend(_image_content(evidence.auxiliary_images))
        else:
            label = "instance" if evidence.mode == "mask" else "zoomed-in instance"
            for path, entity, confidence in zip(evidence.auxiliary_images, evidence.entities, evidence.confidences):
                content.extend(_image_content((path,)))
                content.append({"type": "text", "text": f"({label}: {entity}, confidence: {confidence:.2f}%)"})
        fallback = f" Explicit fallback: {evidence.fallback}." if evidence.fallback else ""
        content.append({"type": "text", "text": f"{fallback}\nQuestion: {question}\nReturn <think>reasoning</think><answer>short answer</answer>."})
        response = self.client.chat([{"role": "system", "content": EGVQA_SYSTEM_PROMPT}, {"role": "user", "content": content}])
        reasoning, answer = parse_reasoned_answer(response)
        plain_response = response.strip()
        if not answer and plain_response and not re.search(r"</?(?:think|answer)\b", plain_response, re.I):
            # Retained CARE SFT rows use answer-only targets, while DAPO rows
            # teach the tagged reasoning format. Accept either checkpoint
            # behavior, but do not silently accept malformed partial tags.
            answer = plain_response
        if not answer:
            raise ValueError("EG-VQA response did not contain the required tags")
        return AnswerRecord(reasoning, answer)


class ChatCoordinator:
    supports_review = True

    def __init__(self, client: OpenAICompatibleClient, max_steps: int = 4):
        self.client = client
        self.max_steps = max(1, max_steps)

    def select(self, images: Sequence[str], question: str, available_modes: Sequence[str]) -> str:
        wire_modes = [_wire_mode(mode) for mode in available_modes]
        prompt = (
            f"Select exactly one evidence tool from {wire_modes} for this medical-image question: {question}. "
            "zoom_in reveals local detail, mask preserves position/shape, and global uses the full image. Return only the tool name."
        )
        response = self.client.chat([{"role": "user", "content": _image_content(images) + [{"type": "text", "text": prompt}]}])
        mode = _parse_mode(response, available_modes)
        if mode is None:
            raise ValueError(f"Coordinator did not select a valid mode: {response}")
        return mode

    def next_step(self, images: Sequence[str], question: str, candidates: dict[str, AnswerRecord], available_modes: Sequence[str]) -> str | AnswerRecord:
        rendered = "\n".join(f"{_wire_mode(mode)}: <think>{item.reasoning}</think><answer>{item.answer}</answer>" for mode, item in candidates.items())
        tools = [_wire_mode(mode) for mode in available_modes]
        prompt = (
            f"Question: {question}\nEvidence answers so far:\n{rendered}\n"
            f"Review their clinical consistency. Either request one unused evidence tool from {tools} as <tool>name</tool>, "
            "or finish with <think>review</think><answer>final short answer</answer>."
        )
        response = self.client.chat([{"role": "user", "content": _image_content(images) + [{"type": "text", "text": prompt}]}])
        tool_match = re.search(r"<tool>(.*?)</tool>", response, re.I | re.S)
        if tool_match:
            mode = _parse_mode(tool_match.group(1), available_modes)
            if mode is None:
                raise ValueError(f"Coordinator requested an unavailable evidence mode: {response}")
            return mode
        reasoning, answer = parse_reasoned_answer(response)
        if not answer:
            raise ValueError("Coordinator returned neither a valid tool request nor a final tagged answer")
        return AnswerRecord(reasoning, answer)

    def review(self, question: str, candidates: dict[str, AnswerRecord]) -> AnswerRecord:
        rendered = "\n".join(f"{mode}: <think>{item.reasoning}</think><answer>{item.answer}</answer>" for mode, item in candidates.items())
        prompt = f"Review evidence-answer consistency only. Question: {question}\n{rendered}\nReturn <think>review</think><answer>final short answer</answer>."
        response = self.client.chat([{"role": "user", "content": prompt}])
        reasoning, answer = parse_reasoned_answer(response)
        if not answer:
            raise ValueError("Coordinator review did not contain the required tags")
        return AnswerRecord(reasoning, answer)


class LocalSelectionCoordinator(ChatCoordinator):
    supports_review = False

    def select(self, images: Sequence[str], question: str, available_modes: Sequence[str]) -> str:
        # The released clue-selection checkpoint was trained and evaluated with the
        # visual_clue_selection_single template, so reproduce it verbatim here
        # instead of the free-form tool-name prompt used by the GPT-5 coordinator.
        template = (
            f"{question} Reply with exactly two tags: <think>your reasoning process</think> then final "
            "answer in <answer>[CLUE]</answer>; the visual clue should be from {zoom_in, mask, global}; "
            "select the most relevant visual clue based on the question and image content.\n"
            "zoom_in provides more visual details, mask provides position and size information, "
            "global focus on the image overview."
        )
        response = self.client.chat([
            {"role": "system", "content": COORDINATION_SYSTEM_PROMPT},
            {"role": "user", "content": _image_content(images) + [{"type": "text", "text": template}]},
        ])
        mode = _parse_mode(response, available_modes)
        if mode is None:
            raise ValueError(f"Local coordinator did not select a valid mode: {response}")
        return mode

    def review(self, question: str, candidates: dict[str, AnswerRecord]) -> AnswerRecord:
        raise NotImplementedError("The local coordinator selects evidence but does not perform iterative review")


class SAMed2DSegmenter:
    """Lazy local backend for the vendored language-conditioned SA-Med2D model."""

    def __init__(self, checkpoint: str, device: str = "cuda", threshold: float = 0.5, output_dir: str = "outputs/masks"):
        self.checkpoint = checkpoint
        self.device = device
        self.threshold = threshold
        self.output_dir = Path(output_dir)
        self._predictor = None

    def _load(self):
        if self._predictor is None:
            try:
                from segment_anything_med2d import build_sam_vit_b
                from segment_anything_med2d.predictor_sammed import SammedPredictor
            except ModuleNotFoundError as error:
                if error.name != "segment_anything_med2d":
                    raise
                vendor = Path(__file__).resolve().parents[2] / "third_party" / "sa_med2d"
                if not vendor.is_dir():
                    raise RuntimeError("Cannot locate the vendored SA-Med2D package; run from a source checkout")
                sys.path.insert(0, str(vendor))
                from segment_anything_med2d import build_sam_vit_b
                from segment_anything_med2d.predictor_sammed import SammedPredictor

            model = build_sam_vit_b(self.checkpoint, text_embed_dim=768, liner_proj=True, layer_wise_fusion=True, modality_embedding=True)
            self._predictor = SammedPredictor(model.to(self.device).eval())
        return self._predictor

    def segment(self, image: str, entity: str) -> MaskRecord:
        predictor = self._load()
        predictor.reset_text()
        predictor.reset_image()
        predictor.set_prompt(entity)
        predictor.set_image(np.asarray(Image.open(image).convert("RGB")))
        logits, _, _ = predictor.predict(return_logits=True)
        logits = np.asarray(logits[0]).squeeze()
        binary = sigmoid(logits) > self.threshold
        self.output_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", entity).strip("-") or "entity"
        source_hash = hashlib.sha1(str(Path(image).resolve()).encode()).hexdigest()[:8]
        path = self.output_dir / f"{Path(image).stem}-{source_hash}-{slug}.png"
        Image.fromarray((binary * 255).astype(np.uint8)).save(path)
        return MaskRecord(entity, str(path), mask_confidence(logits))
