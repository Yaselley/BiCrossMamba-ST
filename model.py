import json

import torch
import torch.nn as nn

from bicrossmamba import BiCrossMamba_ST
from wav2vec2 import Wav2Vec2Model, Wav2Vec2Config
from config import W2V_XLSR_CONFIG, W2V_XLSR_CKPT


class SSLModel(nn.Module):
    """
    Self-supervised learning backbone (Wav2Vec 2.0 / XLS-R), fully fine-tuned.

    Modes:
      - training=True : loads pre-trained weights from checkpoint; all
        parameters remain trainable (full fine-tuning).
      - training=False: builds architecture from saved config for inference
        (weights are loaded externally).
    """

    def __init__(self, config, ckpt_path=W2V_XLSR_CKPT, config_path=W2V_XLSR_CONFIG, training=True):
        super().__init__()

        if training:
            assert ckpt_path is not None, "ckpt_path must be provided in training mode."
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ckpt_config = ckpt["cfg"]["model"]

            model_cfg = Wav2Vec2Config(**ckpt_config)
            self.w2v = Wav2Vec2Model(model_cfg)
            self.w2v.load_state_dict(ckpt["model"], strict=True)
        else:
            with open(config_path, "r") as f:
                cfg_dict = json.load(f)

            model_cfg = Wav2Vec2Config(**cfg_dict)
            self.w2v = Wav2Vec2Model(model_cfg)

    def forward(self, input_data):
        input_data = input_data.squeeze(1)
        return self.w2v(input_data, mask=False, features_only=True)["x"]


class SSL_BiCrossMamba_Model(nn.Module):
    """
    Full pipeline: Wav2Vec2 (fully fine-tuned) → BiCrossMamba-ST classifier.

    The SSL backbone extracts contextualised frame-level features (B, T, 1024).
    BiCrossMamba-ST performs spectral-temporal modeling with bidirectional Mamba
    and mutual cross-attention, outputting (cos_theta, phi_theta) for A-Softmax.
    """

    def __init__(self, config):
        super().__init__()
        self.ssl = SSLModel(config, training=config.get("training", True))

        bicrossmamba_config = {
            "input_dim": 1024,
            "n_layers": config.get("n_layers", 3),
        }
        self.backend = BiCrossMamba_ST(bicrossmamba_config)

    def forward(self, x):
        x = self.ssl(x)
        x = self.backend(x)
        return x
