import io
import numpy as np
import scipy.io.wavfile as wav
import torch
import torchaudio.transforms as T
from datasets import Audio, load_dataset
from torch.utils.data import Dataset, DataLoader


class HFSpeechCommandsDataset(Dataset):
    """
    Hugging Face上の音声コマンドデータセット (Free Spoken Digit Dataset: 0〜9の音声分類)。
    google/speech_commands と同様に10クラスの音声分類タスクに対応し、
    ConformerClassifier 等の入力 (B, seq_len=100, n_mels=80) に適合する Mel スペクトログラムを抽出します。
    """
    def __init__(self, target_classes=None, seq_len=100, n_mels=80, max_samples=300, split="train"):
        if target_classes is None:
            # 0〜9の10クラス
            self.target_classes = [str(i) for i in range(10)]
        else:
            self.target_classes = [str(c) for c in target_classes]

        self.label_map = {cls: idx for idx, cls in enumerate(self.target_classes)}
        # FSDD のサンプリングレートは 8,000 Hz
        self.sample_rate = 8000
        self.mel_transform = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=512,
            hop_length=80,
            n_mels=n_mels,
        )
        self.seq_len = seq_len

        # Parquet形式で提供されているFree Spoken Digit Datasetを取得 (Audio decoding を scikit/scipy で行い torchcodec 依存を回避)
        ds = load_dataset("mteb/free-spoken-digit-dataset", split=split)
        ds = ds.cast_column("audio", Audio(decode=False))
        ds = ds.shuffle(seed=42)

        self.data = []
        for sample in ds:
            label_name = str(sample["label"])

            if label_name in self.label_map:
                if "bytes" in sample["audio"] and sample["audio"]["bytes"] is not None:
                    _, data = wav.read(io.BytesIO(sample["audio"]["bytes"]))
                    waveform = torch.from_numpy(data.astype(np.float32) / 32768.0)
                    if waveform.ndim == 1:
                        waveform = waveform.unsqueeze(0)
                elif "array" in sample["audio"]:
                    waveform = torch.tensor(sample["audio"]["array"], dtype=torch.float32).unsqueeze(0)
                else:
                    continue

                mel = self.mel_transform(waveform).squeeze(0).transpose(0, 1)  # (T, n_mels=80)

                # 長さを seq_len (100) にパディングまたはクロップ
                if mel.shape[0] < self.seq_len:
                    pad = torch.zeros(self.seq_len - mel.shape[0], n_mels)
                    mel = torch.cat([mel, pad], dim=0)
                else:
                    mel = mel[:self.seq_len, :]

                self.data.append((mel, self.label_map[label_name]))
                if len(self.data) >= max_samples:
                    break

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx][0], self.data[idx][1]