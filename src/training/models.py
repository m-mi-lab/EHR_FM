"""The five model families behind one interface: encode, token_logits (pretraining head) and
forward_clf (classification head). Bidirectional models are pretrained on masked tokens and
mean-pooled; causal ones predict the next token and are read at their last real token.
Every model's size, window, batch and autocast type come from its file in src/conf/model.
"""

import hashlib
import math
from pathlib import Path

import torch
import torch.nn as nn

from src import config
from src.data.dataset import PAD

SETTINGS = config.models()
CONTEXT = {name: settings["context"] for name, settings in SETTINGS.items()}
AMP_DTYPE = {
    name: torch.bfloat16
    for name, settings in SETTINGS.items()
    if settings["amp_dtype"] == "bfloat16"
}


class _PosEnc(nn.Module):
    def __init__(self, d, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def _safe_pad_mask(mask):
    """Padding mask for torch attention; a row that is all padding keeps position 0 attendable,
    because a softmax over nothing gives NaN."""
    pad = mask == 0
    empty = pad.all(dim=1)
    if empty.any():
        pad = pad.clone()
        pad[empty, 0] = False
    return pad


def _guard_attention_mask(mask):
    """The same guard for a Hugging Face attention mask (1 = attend)."""
    empty = mask.sum(1) == 0
    if empty.any():
        mask = mask.clone()
        mask[empty, 0] = 1
    return mask


class _Base(nn.Module):
    causal = False

    def _heads(self, vocab, d, dropout):
        self.drop = nn.Dropout(dropout)
        self.mlm = nn.Linear(d, vocab)
        self.clf = nn.Linear(d, 1)

    def token_logits(self, code, mask):
        return self.mlm(self.encode(code, mask))

    def forward_clf(self, code, mask):
        h = self.encode(code, mask)
        if self.causal:
            idx = mask.sum(1).clamp(min=1) - 1
            pooled = h[torch.arange(h.size(0), device=h.device), idx]
        else:
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.clf(self.drop(pooled)).squeeze(-1)


def _add_residual_dropout(branches, p):
    """Dropout on the output of every sublayer branch, which Hugging Face Mistral and Mamba lack.

    The branch is hooked and not the whole layer, so the residual stream itself is never zeroed.
    """
    drop = nn.Dropout(p)

    def hook(module, args, output):
        if isinstance(output, tuple):
            return (drop(output[0]),) + tuple(output[1:])
        return drop(output)

    for br in branches:
        br.register_forward_hook(hook)
    return drop


class BiLSTM(_Base):
    causal = False

    def __init__(self, vocab, d=768, layers=4, dropout=0.1, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        self.lstm = nn.LSTM(
            d,
            d // 2,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self._heads(vocab, d, dropout)

    def encode(self, code, mask):
        h, _ = self.lstm(self.drop(self.emb(code)))
        return h


class BERT(_Base):
    """Bidirectional pre-norm transformer encoder."""

    causal = False

    def __init__(self, vocab, d=768, layers=12, heads=12, dropout=0.1, **kw):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=PAD)
        self.pos = _PosEnc(d)
        layer = nn.TransformerEncoderLayer(
            d, heads, d * 4, dropout, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers)
        self._heads(vocab, d, dropout)

    def encode(self, code, mask):
        return self.enc(
            self.pos(self.drop(self.emb(code))), src_key_padding_mask=_safe_pad_mask(mask)
        )


class GPT2(BERT):
    """The BERT encoder under a causal attention mask."""

    causal = True

    def encode(self, code, mask):
        L = code.size(1)
        causal = torch.triu(torch.ones(L, L, device=code.device, dtype=torch.bool), 1)
        return self.enc(
            self.pos(self.drop(self.emb(code))),
            mask=causal,
            src_key_padding_mask=_safe_pad_mask(mask),
        )


class Mistral(_Base):
    """Hugging Face MistralModel: rotary positions, SwiGLU, RMSNorm, grouped-query attention."""

    causal = True

    def __init__(self, vocab, d=768, layers=12, heads=12, dropout=0.1, **kw):
        super().__init__()
        from transformers import MistralConfig, MistralModel

        cfg = MistralConfig(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=max(heads // 4, 1),
            intermediate_size=d * 4,
            max_position_embeddings=4096,
            pad_token_id=PAD,
            attention_dropout=dropout,
        )
        self.backbone = MistralModel(cfg)
        self._layer_drop = _add_residual_dropout(
            [l.self_attn for l in self.backbone.layers] + [l.mlp for l in self.backbone.layers],
            dropout,
        )
        self._heads(vocab, d, dropout)

    def encode(self, code, mask):
        return self.backbone(
            input_ids=code, attention_mask=_guard_attention_mask(mask)
        ).last_hidden_state


class Mamba(_Base):
    """Hugging Face MambaModel, a causal scan without attention mask: padding on the right
    cannot reach earlier positions.

    One block is about half a transformer block, so Mamba is run at twice the depth of the others.
    """

    causal = True

    def __init__(self, vocab, d=768, layers=12, dropout=0.1, **kw):
        super().__init__()
        from transformers import MambaConfig, MambaModel

        cfg = MambaConfig(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=layers,
            state_size=16,
            expand=2,
            conv_kernel=4,
            pad_token_id=PAD,
        )
        self.backbone = MambaModel(cfg)
        self._layer_drop = _add_residual_dropout([b.mixer for b in self.backbone.layers], dropout)
        self._heads(vocab, d, dropout)

    def encode(self, code, mask):
        return self.backbone(input_ids=code).last_hidden_state


ARCHITECTURES = {"bilstm": BiLSTM, "bert": BERT, "gpt2": GPT2, "mistral": Mistral, "mamba": Mamba}
MODEL_CLASS = {name: ARCHITECTURES[settings["architecture"]] for name, settings in SETTINGS.items()}


def build(name, vocab, d=768, **kw):
    return MODEL_CLASS[name](vocab, d=d, **kw)


def load_finetuned(file, device="cuda"):
    """The fine-tuned model of a checkpoint in evaluation mode, and the hash of its parameter names
    that the sweep results store."""
    file = Path(file)
    assert (file.parent / "result.json").exists(), f"unfinished fine-tune: no result.json at {file}"
    checkpoint = torch.load(file, map_location="cpu")
    net = build(
        checkpoint["arch"],
        checkpoint["vocab"],
        d=checkpoint["d"],
        layers=checkpoint["layers"],
        heads=checkpoint["heads"],
    ).to(device)
    net.load_state_dict(checkpoint["model"])
    net.eval()
    names_hash = hashlib.sha256(str(sorted(checkpoint["model"].keys())).encode()).hexdigest()[:12]
    return net, names_hash
