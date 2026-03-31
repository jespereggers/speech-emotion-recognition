import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from torch_pipelines.models_w2v import MaskedAttentionPool1D


def _select_bundle(name: str):
    name = (name or "").lower()
    if "hbr" in name or "hubert" in name:
        return torchaudio.pipelines.HUBERT_BASE
    return torchaudio.pipelines.WAV2VEC2_BASE


def _lengths_to_mask(lengths: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
    """
    lengths: [B] valid frame lengths
    returns bool mask [B, 1, T]
    """
    lengths = lengths.to(device)
    t = torch.arange(max_len, device=device).unsqueeze(0)  # [1, T]
    mask = t < lengths.unsqueeze(1)  # [B, T]
    return mask.unsqueeze(1)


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
        unfreeze_last: int = None,
    ):
        super().__init__()
        self.bundle = _select_bundle(encoder_name)
        self.encoder = self.bundle.get_model()
        self.subsample = 320  # approx audio samples per encoder timestep for wav2vec2/hubert base

        # fully fine-tune encoder (no freezing)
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
            mask = _lengths_to_mask(feat_len, h.size(2), h.device)
        else:
            mask = torch.ones(h.size(0), 1, h.size(2), device=h.device, dtype=torch.bool)

        z = self.pool(h, mask)
        z = self.dropout(F.relu(self.fc1(z)))
        logits = self.fc2(z)
        return logits


class Wav2Vec2CNNTransformerAttnClassifier(nn.Module):
    """
    End-to-end wav2vec2/HuBERT fine-tuning with:
    SSL encoder -> learnable top-layer fusion -> temporal CNN neck -> Transformer encoder -> attention pooling -> MLP head.

    Designed for stronger out-of-domain generalization than the plain attention head.
    """
    def __init__(
        self,
        n_classes: int,
        encoder_name: str = "hubert",
        proj_dim: int = 256,
        hidden: int = 256,
        trns_heads: int = 8,
        trns_layers: int = 2,
        mlp_hidden: int = 192,
        attn_hidden: int = 128,
        dropout: float = 0.35,
        last_n_layers: int = 8,
        time_mask_prob: float = 0.35,
        time_mask_width: int = 10,
        chan_mask_prob: float = 0.25,
        chan_mask_width: int = 24,
    ):
        super().__init__()
        self.bundle = _select_bundle(encoder_name)
        self.encoder = self.bundle.get_model()
        self.subsample = 320

        # Fully unfrozen fine-tuning.
        for p in self.encoder.parameters():
            p.requires_grad = True

        feat_dim = getattr(self.encoder, "encoder_embed_dim", None)
        if feat_dim is None:
            try:
                feat_dim = self.encoder.encoder.layers[0].self_attn.kdim
            except Exception:
                feat_dim = 768

        self.last_n_layers = int(max(1, last_n_layers))
        self.layer_mix_logits = nn.Parameter(torch.zeros(self.last_n_layers))

        self.input_proj = nn.Linear(feat_dim, proj_dim)
        self.input_ln = nn.LayerNorm(proj_dim)

        self.conv1 = nn.Conv1d(proj_dim, hidden, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden)

        self.pos_emb = nn.Parameter(torch.zeros(1, 2048, hidden))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=trns_heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.trns = nn.TransformerEncoder(enc_layer, num_layers=trns_layers)

        self.dropout = nn.Dropout(dropout)
        self.pool = MaskedAttentionPool1D(in_channels=hidden, attn_hidden=attn_hidden)
        self.fc1 = nn.Linear(hidden, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, n_classes)

        self.time_mask_prob = float(time_mask_prob)
        self.time_mask_width = int(max(1, time_mask_width))
        self.chan_mask_prob = float(chan_mask_prob)
        self.chan_mask_width = int(max(1, chan_mask_width))

    def _feat_lengths(self, wav_lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        feat_len = torch.div(wav_lengths + self.subsample - 1, self.subsample, rounding_mode="floor")
        return torch.clamp(feat_len, max=max_len)

    def _mix_top_layers(self, feats):
        k = min(self.last_n_layers, len(feats))
        selected = feats[-k:]  # list of [B, T, C]
        stack = torch.stack(selected, dim=0)  # [k, B, T, C]
        logits = self.layer_mix_logits[:k]
        w = torch.softmax(logits, dim=0).view(k, 1, 1, 1)
        return (stack * w).sum(dim=0)  # [B, T, C]

    def _apply_feature_masks(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, T], mask: [B,1,T]
        SpecAugment-style masking on latent sequence features.
        """
        if not self.training:
            return x
        B, C, T = x.shape
        valid_lengths = mask.squeeze(1).sum(dim=1).to(torch.long)
        # Avoid in-place edits on the autograd-tracked activation tensor.
        out = x.clone()
        for i in range(B):
            t_valid = int(valid_lengths[i].item())
            if t_valid <= 1:
                continue
            if self.time_mask_prob > 0 and torch.rand(1, device=x.device).item() < self.time_mask_prob:
                span = min(self.time_mask_width, t_valid)
                if span > 0:
                    start = int(torch.randint(0, max(1, t_valid - span + 1), (1,), device=x.device).item())
                    out[i, :, start:start + span] = 0.0
            if self.chan_mask_prob > 0 and torch.rand(1, device=x.device).item() < self.chan_mask_prob:
                c_span = min(self.chan_mask_width, C)
                start_c = int(torch.randint(0, max(1, C - c_span + 1), (1,), device=x.device).item())
                out[i, start_c:start_c + c_span, :] = 0.0
        return out

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor = None):
        feats, _ = self.encoder.extract_features(wav)
        h = self._mix_top_layers(feats)                # [B, T, C]
        h = self.input_ln(self.input_proj(h))          # [B, T, proj]
        h = self.dropout(h)

        x = h.transpose(1, 2)                          # [B, proj, T]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        if lengths is not None:
            feat_len = self._feat_lengths(lengths.to(x.device), x.size(2))
            mask = _lengths_to_mask(feat_len, x.size(2), x.device)
        else:
            mask = torch.ones(x.size(0), 1, x.size(2), device=x.device, dtype=torch.bool)

        x = self._apply_feature_masks(x, mask)
        x = self.dropout(x)

        seq = x.transpose(1, 2)                        # [B, T, hidden]
        T = seq.size(1)
        pos = self.pos_emb[:, :T, :]
        seq = seq + pos
        key_padding_mask = ~mask.squeeze(1)            # [B, T]
        seq = self.trns(seq, src_key_padding_mask=key_padding_mask)
        seq = self.dropout(seq)

        z = self.pool(seq.transpose(1, 2), mask)      # [B, hidden]
        z = self.dropout(F.gelu(self.fc1(z)))
        logits = self.fc2(z)
        return logits
