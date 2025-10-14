import torch
import torchaudio

class Wav2VecEncoder:
    """
    Encapsulates pretrained wav2vec2 feature extraction.
    Returns fixed-length embeddings for input audio.
    """
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Load pretrained wav2vec2 base model (feature extractor only)
        self.bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.model = self.bundle.get_model().to(self.device)
        self.model.eval()
        self.sample_rate = self.bundle.sample_rate

    @torch.no_grad()
    def extract(self, waveform):
        """
        waveform: Tensor of shape [1, num_samples] or [num_samples]
        Returns: Tensor [embedding_dim, time_frames]
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        features, _ = self.model.extract_features(waveform)
        # features is a list of layer outputs; use last layer
        last_layer = features[-1]  # shape: [batch, time, dim]
        return last_layer.squeeze(0).transpose(0, 1).cpu()  # [dim, time]
