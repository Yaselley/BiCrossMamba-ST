import numpy as np
import librosa
from config import DEFAULT_MAX_LEN


def pad(x: np.ndarray, max_len: int = DEFAULT_MAX_LEN) -> np.ndarray:
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(np.ceil(max_len / x_len))
    return np.tile(x, num_repeats)[:max_len]


def pad_random(x: np.ndarray, max_len: int = DEFAULT_MAX_LEN) -> np.ndarray:
    x_len = x.shape[0]
    if x_len > max_len:
        start = np.random.randint(0, x_len - max_len)
        return x[start : start + max_len]
    num_repeats = int(np.ceil(max_len / x_len))
    return np.tile(x, num_repeats)[:max_len]


def extract_fft(wav_path: str) -> np.ndarray:
    y, _ = librosa.load(wav_path, sr=16000)
    return pad_random(y)


def extract_fft_eval_dev(wav_path: str) -> np.ndarray:
    y, _ = librosa.load(wav_path, sr=16000)
    return pad(y)
