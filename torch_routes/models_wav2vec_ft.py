import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from torch_routes.models_w2v import MaskedAttentionPool1D


def _select_bundle(name: str):
    name = (name or "").lower()
    if "hbr" in name or "hubert" in name:
        return torchaudio.pipelines.HUBERT_BASE
    return torchaudio.pipelines.WAV2VEC2_BASE


class Wav2Vec2AttnClassifier(nn.Module):
    """
    End-to-end wav2vec2/Hubert fine-tune with global attention pooling and MLP head.
    """
    def __init__(
        self,
        n_classes: int,
        dropout: float = 0.3,
        attn_hidden: int = 128,
        mlp_hidden: int = 128,
        encoder_name: str = "wav2vec2",
        unfreeze_last: int = 4,
    ):
        super().__init__()
        self.bundle = _select_bundle(encoder_name)
        self.encoder = self.bundle.get_model()
        self.subsample = 320  # approx audio samples per encoder timestep for wav2vec2/hubert base

        # freeze all encoder params first, then unfreeze the last N transformer layers
        for p in self.encoder.parameters():
            p.requires_grad = False
        try:
            layers = self.encoder.encoder.transformer.layers
            if unfreeze_last is None or unfreeze_last <= 0:
                pass
            else:
                for layer in layers[-int(unfreeze_last):]:
                    for p in layer.parameters():
                        p.requires_grad = True
            # always unfreeze feature_projection to adapt scales
            for p in self.encoder.encoder.feature_projection.parameters():
                p.requires_grad = True
        except Exception:
            # if structure differs, fall back to fully trainable
            for p in self.encoder.parameters():
                p.requires_grad = True

        feat_dim = getattr(self.encoder, "encoder_embed_dim", None)
        if feat_dim is None:
            try:
                feat_dim = self.encoder.encoder.layers[0].self_attn.kdim
            except Exception:
                feat_dim = 768
        self.dropout = nn.Dropout(dropout)
        self.pool = MaskedAttentionPool1D(in_channels=feat_dim, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(feat_dim, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

    def _feat_lengths(self, wav_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        feat_len = torch.div(wav_lengths + self.subsample - 1, self.subsample, rounding_mode="floor")
        return torch.clamp(feat_len, max=max_len)

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor = None):
        feats, _ = self.encoder.extract_features(wav)
        h = feats[-1].transpose(1, 2)  # [B, C, T]

        if lengths is not None:
            feat_len = self._feat_lengths(lengths.to(h.device), h.size(2))
            B, T_feat = h.size(0), h.size(2)
            mask = torch.zeros(B, 1, T_feat, device=h.device, dtype=torch.bool)
            for i, fl in enumerate(feat_len):
                mask[i, 0, : int(fl.item())] = True
        else:
            mask = torch.ones(h.size(0), 1, h.size(2), device=h.device, dtype=torch.bool)

        z = self.pool(h, mask)
        z = self.dropout(F.relu(self.fc1(z)))
        logits = self.fc2(z)
        return logits
