"""Student model (Qwen3-Embedding-0.6B -> 2048-d SOMA subspace) & Drop-in Kimodo Encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Standard Qwen3-Embedding last-token pooling (works for both left and right padding)."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


class SOMAStudentModel(nn.Module):
    """Qwen3-Embedding-0.6B backbone + centered residual MLP predicting 2048-d SOMA [z_root; z_body]."""

    def __init__(
        self,
        backbone_name: str = "Qwen/Qwen3-Embedding-0.6B",
        cache_dir: Optional[str] = None,
        mean_z: Optional[torch.Tensor] = None,
        out_dim: int = 2048,
        mlp_hidden: int = 2048,
        dropout: float = 0.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = AutoModel.from_pretrained(
            backbone_name,
            cache_dir=cache_dir,
            dtype=dtype,
        )
        hidden_size = int(self.backbone.config.hidden_size)
        self.hidden_size = hidden_size
        self.out_dim = out_dim

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, out_dim),
        )
        # Small init on last layer so step 0 starts cleanly near mean_z
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

        if mean_z is None:
            mean_z = torch.zeros(out_dim, dtype=torch.float32)
        self.register_buffer("mean_z", mean_z.detach().float().clone())

    def forward_delta(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Predict centered residual dz_hat = z_hat - mean_z in float32."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        pooled = last_token_pool(outputs.last_hidden_state, attention_mask)
        # Keep projection head in fp32 for crisp numerical precision on scale/bias
        return self.head(pooled.float())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Predict full 2048-d SOMA projected vector z_hat = mean_z + dz_hat in float32."""
        return self.mean_z.unsqueeze(0) + self.forward_delta(input_ids, attention_mask)


def prepare_qwen3_tokenizer(backbone_name: str = "Qwen/Qwen3-Embedding-0.6B", cache_dir: Optional[str] = None):
    tok = AutoTokenizer.from_pretrained(backbone_name, cache_dir=cache_dir, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize_for_qwen3(
    tokenizer,
    texts: list[str],
    max_length: int = 128,
) -> dict[str, torch.Tensor]:
    """Tokenize texts with trailing EOS token (matching Qwen3-Embedding pretraining)."""
    eos = tokenizer.eos_token or ""
    if eos:
        texts = [t if t.endswith(eos) else (t + eos) for t in texts]
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


class DistilledSOMAEncoder:
    """100% drop-in replacement for Kimodo's LLM2VecEncoder on Kimodo-SOMA-RP-v1.2.

    Internally predicts z_hat in R^2048 and maps to y_hat = z_hat @ W_pinv.T in R^4096 so that
    Kimodo's frozen root_model.embed_text and body_model.embed_text recover z_hat to ~1e-6.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str = "auto",
        dtype: str = "bfloat16",
        max_length: int = 128,
        cache_dir: Optional[str] = None,
    ) -> None:
        ckpt_dir = Path(checkpoint_dir)
        meta = torch.load(ckpt_dir / "student_soma.pt", map_location="cpu", weights_only=True)
        backbone_name = meta["backbone_name"]
        torch_dtype = getattr(torch, dtype)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device
        self.max_length = max_length
        self.llm_dim = 4096

        self.tokenizer = prepare_qwen3_tokenizer(str(ckpt_dir) if (ckpt_dir / "tokenizer.json").exists() else backbone_name, cache_dir=cache_dir)
        self.model = SOMAStudentModel(
            backbone_name=backbone_name,
            cache_dir=cache_dir,
            mean_z=meta["mean_z"],
            out_dim=meta.get("out_dim", 2048),
            mlp_hidden=meta.get("mlp_hidden", 2048),
            dtype=torch_dtype,
        )
        self.model.load_state_dict(meta["state_dict"], strict=True)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        # Fixed Moore-Penrose pseudoinverse W_pinv: (4096, 2048)
        self.W_pinv = meta["W_pinv"].float().to(device)  # (4096, 2048)

    def to(self, device):
        self._device = str(device) if not isinstance(device, str) else device
        self.model = self.model.to(self._device)
        self.W_pinv = self.W_pinv.to(self._device)
        return self

    def eval(self):
        self.model.eval()
        return self

    def get_device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode_2048(self, texts: list[str], batch_size: int = 128) -> torch.Tensor:
        outs = []
        for i in range(0, len(texts), batch_size):
            batch = tokenize_for_qwen3(self.tokenizer, texts[i : i + batch_size], max_length=self.max_length)
            input_ids = batch["input_ids"].to(self._device)
            attention_mask = batch["attention_mask"].to(self._device)
            z = self.model(input_ids, attention_mask)
            outs.append(z)
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def __call__(self, text: list[str] | str):
        is_string = False
        if isinstance(text, str):
            text = [text]
            is_string = True

        z_hat = self.encode_2048(text)  # (B, 2048) float32
        y_hat = z_hat @ self.W_pinv.T  # (B, 4096) float32

        encoded_text = y_hat[:, None, :]  # (B, 1, 4096)
        lengths = np.ones(len(encoded_text), dtype=int).tolist()

        if is_string:
            encoded_text = encoded_text[0]  # (1, 4096)
            lengths = lengths[0]

        return encoded_text, lengths
