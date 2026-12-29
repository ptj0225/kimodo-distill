# SPDX-License-Identifier: Apache-2.0
"""Drop-in loader for Kimodo-SOMA-RP-v1.2-Lite-KO (8-step nocfg denoiser + bilingual EN/KO Qwen3-0.6B encoder).

Usage:
    from kimodo_lite import load_kimodo_lite

    model = load_kimodo_lite("attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO", device="cuda")
    output = model(
        ["A person jumps in the air and waves both hands excitedly."],  # or Korean!
        [120],
        num_denoising_steps=8,
        cfg_type="nocfg",
        post_processing=True,
        return_numpy=True,
    )
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Standard Qwen3-Embedding last-token pooling (supports both left and right padding)."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


class SOMAStudentEncoderModule(nn.Module):
    """Qwen3-Embedding-0.6B backbone + centered residual MLP predicting 2048-d SOMA [z_root; z_body]."""

    def __init__(
        self,
        backbone_config,
        out_dim: int = 2048,
        mlp_hidden: int = 2048,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_config(backbone_config, dtype=dtype)
        hidden_size = int(backbone_config.hidden_size)
        self.hidden_size = hidden_size
        self.out_dim = out_dim

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(mlp_hidden, out_dim),
        )
        self.register_buffer("mean_z", torch.zeros(out_dim, dtype=torch.float32))

    def forward_delta(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        pooled = last_token_pool(outputs.last_hidden_state, attention_mask)
        return self.head(pooled.float())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.mean_z.unsqueeze(0) + self.forward_delta(input_ids, attention_mask)


class DistilledSOMAEncoder:
    """Drop-in replacement for Kimodo's LLM2VecEncoder (EN + KO, ~1.37 GB VRAM, pure safetensors)."""

    def __init__(
        self,
        text_encoder_dir: str | Path,
        device: str = "auto",
        dtype: str = "bfloat16",
        max_length: Optional[int] = None,
    ) -> None:
        enc_dir = Path(text_encoder_dir)
        head_cfg = json.loads((enc_dir / "soma_head_config.json").read_text(encoding="utf-8"))
        backbone_cfg = AutoConfig.from_pretrained(str(enc_dir), local_files_only=True)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = str(device)
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.max_length = int(max_length or head_cfg.get("max_length", 128))
        self.llm_dim = int(head_cfg.get("llm_dim", 4096))

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(enc_dir), padding_side="left", local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = SOMAStudentEncoderModule(
            backbone_config=backbone_cfg,
            out_dim=int(head_cfg.get("out_dim", 2048)),
            mlp_hidden=int(head_cfg.get("mlp_hidden", 2048)),
            dtype=torch_dtype,
        )

        weights = load_file(str(enc_dir / "model.safetensors"), device="cpu")
        w_pinv = weights.pop("W_pinv")
        self.model.load_state_dict(weights, strict=True)
        # Move backbone to target device without altering FP32 RoPE inv_freq buffer dtype
        self.model.backbone.to(device=self._device)
        if torch_dtype != torch.bfloat16:
            for p in self.model.backbone.parameters():
                p.data = p.data.to(dtype=torch_dtype)
        self.model.head.to(device=self._device, dtype=torch.float32)
        self.model.mean_z = self.model.mean_z.to(device=self._device, dtype=torch.float32)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.W_pinv = w_pinv.float().to(self._device)  # (4096, 2048)

    def to(self, device):
        self._device = str(device) if not isinstance(device, str) else device
        self.model.backbone.to(device=self._device)
        self.model.head.to(device=self._device)
        self.model.mean_z = self.model.mean_z.to(device=self._device)
        self.W_pinv = self.W_pinv.to(device=self._device)
        return self

    def eval(self):
        self.model.eval()
        return self

    def get_device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode_2048(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        eos = self.tokenizer.eos_token or ""
        outs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            if eos:
                chunk = [t if t.endswith(eos) else (t + eos) for t in chunk]
            batch = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = batch["input_ids"].to(self._device)
            attention_mask = batch["attention_mask"].to(self._device)
            outs.append(self.model(input_ids, attention_mask))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def __call__(self, text: list[str] | str):
        is_string = isinstance(text, str)
        if is_string:
            text = [text]

        z_hat = self.encode_2048(text)  # (B, 2048) float32
        y_hat = z_hat @ self.W_pinv.T   # (B, 4096) float32

        encoded_text = y_hat[:, None, :]  # (B, 1, 4096)
        lengths = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            encoded_text = encoded_text[0]
            lengths = lengths[0]

        return encoded_text, lengths


def load_kimodo_lite(
    repo_or_dir: str | Path = "attention-is-all-i-want/Kimodo-SOMA-RP-v1.2-Lite-KO",
    device: Optional[str] = None,
    text_encoder_dtype: str = "bfloat16",
    denoiser_dtype: str = "float32",
    eval_mode: bool = True,
    local_files_only: bool = False,
):
    """Load Kimodo-SOMA-RP-v1.2-Lite-KO from a local directory or Hugging Face repo ID.

    Returns a native ``kimodo.model.Kimodo`` instance configured with ``cfg_type='nocfg'``
    and the distilled bilingual EN/KO ``DistilledSOMAEncoder``.
    """
    from kimodo.model.loading import instantiate_from_dict

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    candidate = Path(repo_or_dir)
    if candidate.is_dir() and (candidate / "config.yaml").is_file():
        model_path = candidate.resolve()
    else:
        model_path = Path(
            snapshot_download(repo_id=str(repo_or_dir), local_files_only=local_files_only)
        )

    text_encoder = DistilledSOMAEncoder(
        text_encoder_dir=model_path / "text_encoder",
        device=device,
        dtype=text_encoder_dtype,
    )

    model_conf = OmegaConf.load(model_path / "config.yaml")
    runtime_conf = OmegaConf.create({"checkpoint_dir": str(model_path)})
    model_cfg = OmegaConf.to_container(OmegaConf.merge(model_conf, runtime_conf), resolve=True)
    model_cfg.pop("checkpoint_dir", None)
    model_cfg["text_encoder"] = None

    model = instantiate_from_dict(model_cfg, overrides={"device": device})
    model.text_encoder = text_encoder

    if denoiser_dtype == "bfloat16":
        model.denoiser.model.root_model.to(torch.bfloat16)
        model.denoiser.model.body_model.to(torch.bfloat16)
        model.motion_rep.float()
        model.skeleton.float()
        _orig_forward = model.denoiser.model.forward

        def _bf16_forward(*args, **kwargs):
            dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
            with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
                out = _orig_forward(*args, **kwargs)
            return out.float() if isinstance(out, torch.Tensor) else out

        model.denoiser.model.forward = _bf16_forward

    if eval_mode:
        model = model.eval()
    return model
