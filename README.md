# BiCrossMamba-ST: 

**Accepted at Interspeech 2025**: BiCrossMamba-ST: Speech Deepfake Detection with Bidirectional Mamba Spectro-Temporal Cross-Attention

> **Paper:** [BiCrossMamba-ST](https://arxiv.org/pdf/2505.13930)

---

## Overview

This repository provides the updated official implementation of **BiCrossMamba-ST**, a synthetic speech detection system that combines a fully fine-tuned self-supervised learning (SSL) backbone with a novel bidirectional Mamba-based spectral-temporal classifier.

### Architecture

```
Raw audio (B, 1, T)
    → Wav2Vec 2.0 / XLS-R backbone (fully fine-tuned)
    → SSL features (B, T, 1024)
    → BiCrossMamba-ST backend
        → RawNet Encoder (1024 → 128 → 2D feature map)
        → Attention Map (spectral-temporal weighting)
        → Parallel BiMamba blocks (spectral & temporal streams)
        → Mutual Cross-Attention (spectral ↔ temporal)
        → Weighted pooling + A-Softmax classifier
    → (cos_θ, φ_θ) → spoof / bonafide
```

**Key components:**

- **Wav2Vec 2.0 / XLS-R (fully fine-tuned)**: The entire SSL backbone is fine-tuned end-to-end, allowing all transformer layers to adapt to the deepfake detection task.
- **BiMambaBlock**: Bidirectional Mamba state-space model that processes sequences in both forward and backward directions, capturing long-range dependencies efficiently.
- **MutualCrossAttention**: Spectral and temporal streams exchange information via cross-attention before final pooling.
- **AngleLinear (A-Softmax)**: Angular margin classifier that learns discriminative embeddings with explicit angular separation between spoof and bonafide classes.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your_username>/BiCrossMamba-ST.git
cd BiCrossMamba-ST

# Create a conda environment
conda create -n bicrossmamba python=3.10
conda activate bicrossmamba

# Install dependencies
pip install -r requirements.txt
```

### Prerequisites

- Python >= 3.10
- CUDA >= 11.8
- A pre-trained Wav2Vec 2.0 / XLS-R checkpoint (e.g., `xlsr2_300m.pt`)

Place the SSL checkpoint in `./ssl_models/xlsr2_300m.pt` or update the path in `config.py`.

---

## Training

1. **Configure data paths** in `config.py`:
   - Set `train_flac` and `dev_flac` to your audio directories
   - Set `train_protocol` and `dev_protocol` to your protocol files

2. **Run training:**

```bash
python main.py \
    --dataset ASV19 \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-6 \
    --n_layers 3 \
    --seed 42 \
    --save_model
```

### Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `ASV19` | Dataset to use (`ASV19` or `ASV5`) |
| `--batch-size` | `32` | Batch size |
| `--epochs` | `100` | Maximum number of epochs |
| `--lr` | `1e-5` | Learning rate |
| `--n_layers` | `3` | Number of BiMamba layers in spectral and temporal streams |
| `--early_stopping` | `10` | Patience for early stopping |
| `--seed` | `42` | Random seed |
| `--save_model` | `False` | Save the best model checkpoint |

---

## Evaluation

1. **Configure the test set** in `config.py` by updating the `TEST` dictionary.

2. **Update checkpoint paths** in `config.py`:
   - `BEST_CKPT`: Path to the best model checkpoint
   - `BEST_CONFIG`: Path to the corresponding config.json

3. **Run evaluation:**

```bash
cd evaluation
python evaluate.py -o output_dir
```

This generates `scores.txt` (per-utterance scores) and `results.txt` (EER) in the output directory.

---

## Project Structure

```
BiCrossMamba-ST/
├── config.py              # Data paths and hyperparameters
├── main.py                # Training entry point
├── model.py               # SSL_BiCrossMamba_Model (SSL + backend)
├── bicrossmamba.py         # BiCrossMamba-ST model and AngleLoss
├── wav2vec2.py             # Wav2Vec 2.0 backbone
├── data_feeder.py          # Dataset and data loading utilities
├── feature_extract.py      # Audio loading and padding
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── evaluation/
│   ├── evaluate.py         # Evaluation script
│   └── compute_eer.py      # EER and t-DCF computation
└── protocols/
    ├── ASV19/              # ASVspoof 2019 LA protocols
    ├── ASV5/               # ASVspoof 5 protocols
    ├── CKPT/               # Best checkpoint configs
    └── w2v_config.json     # Wav2Vec 2.0 model configuration
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{bicrossmamba2025,
  title     = {BiCrossMamba-ST: Speech Deepfake Detection with Bidirectional Mamba Spectro-Temporal Cross-Attention},
  booktitle = {Proc. Interspeech},
  year      = {2025},
  note      = {https://arxiv.org/abs/2505.13930}
}
```

---

## License

This project is released for academic research purposes.
