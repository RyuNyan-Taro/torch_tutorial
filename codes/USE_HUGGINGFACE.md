**概要**

`codes/node_fno_demo.py` および `codes/sequence_models_demo.py` に実装されているモデル群を、Hugging Face Hub（`datasets` ライブラリ）から取得可能な実データセットと連携させて学習・評価するためのデータ取得手順および学習パイプラインの実装方法をまとめました。

各モデルが前提とする入力テンソル形状（Shape）と、Hugging Face上の最適データセット、前処理変換（Transform）、学習コードの対応一覧は以下の通りです。

| 対象ファイル | モデル名 | 想定入力 Shape / タスク | 推奨 Hugging Face データセット |
| :--- | :--- | :--- | :--- |
| `node_fno_demo.py` | `NeuralODEBlock` | `(B, 2)` $\rightarrow$ `(B, 2)` / 連続時間軌道予測 | `pdebench/1D_CFD` または 時系列バイタル `physionet-challenge` |
| `node_fno_demo.py` | `FNO1d` | `(B, 64, 2)` $\rightarrow$ `(B, 64, 1)` / 作用素写像 | `pdebench/PDEBench` (1D Burgers / 1D Diffusion-Reaction) |
| `sequence_models_demo.py` | `ConformerClassifier` | `(B, 100, 80)` $\rightarrow$ `(B, 10)` / 音声分類 | `speech_commands` (Google Speech Commands v2) |
| `sequence_models_demo.py` | `PatchTSTForecaster` | `(B, 96, 7)` $\rightarrow$ `(B, 24, 7)` / 多変量予測 | `alexthe/ETT` (`ETTh1` / 電力設備温度・負荷) |
| `sequence_models_demo.py` | `iTransformerForecaster` | `(B, 96, 7)` $\rightarrow$ `(B, 24, 7)` / 変量トークン予測 | `alexthe/ETT` (`ETTh1` または `electricity`) |
| `sequence_models_demo.py` | `TimesNetForecaster` | `(B, 96, 7)` $\rightarrow$ `(B, 24, 7)` / 2D周期性モデル | `alexthe/ETT` (`ETTh1` : 周期 `period=24` (24時間)) |
| `sequence_models_demo.py` | `MambaForecaster` | `(B, 96, 7)` $\rightarrow$ `(B, 24, 7)` / 選択的状態空間モデル | `alexthe/ETT` (`ETTh1` 多変量時系列) |

---

**事前準備: 必要なライブラリのインストール**

```bash
uv add datasets torchaudio torchvision pandas scikit-learn
```

---

**1. `node_fno_demo.py` のモデル**

**1.1 Neural ODE (`NeuralODEBlock`, `ODEFunc`)**

**データセット概要 & 取得方法**

Neural ODE は初期状態ベクトル $h_0$ から終端状態 $h_T$（または全時間軌道）を連続積分により予測します。Hugging Face 上の物理シミュレーション・軌道ベンチマーク（`pdebench/PDEBench` の常微分方程式/低次元粒子軌道）や、医療時系列軌道（例: `physionet` チャレンジの患者バイタル遷移）が利用可能です。ここでは物理挙動（減衰調和振動子に類似した1D/2D軌道）をベンチマークデータセットから抽出する例を示します。

```python
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import numpy as np

# Hugging Faceから低次元時系列・粒子軌道系データをロード（例: PDEBench 1D系列）
# 代替として自前のCSV/ParquetデータやHF上の時系列レコードを取得可能
def load_ode_hf_dataset():
    # 例: 物理シミュレーションまたは時系列テーブルデータ
    dataset = load_dataset("pdebench/PDEBench", "1D_Burgers", split="train", streaming=True)
    
    # 2次元の初期状態 (x0, v0) と 終端状態 (xT, vT) のペアを作成
    records = []
    for item in dataset.take(256):
        # 空間平均値と時間差分などの2変量状態ベクトルを抽出
        data_arr = np.array(item["data"]) # (T, X)
        x0 = data_arr[0, :2]  # t=0 での2点観測
        xt = data_arr[-1, :2] # t=T での2点観測
        records.append((x0, xt))
    return records

class HFODEDataset(Dataset):
    def __init__(self, records):
        self.x0 = torch.tensor([r[0] for r in records], dtype=torch.float32)
        self.xt = torch.tensor([r[1] for r in records], dtype=torch.float32)

    def __len__(self):
        return len(self.x0)

    def __getitem__(self, idx):
        return self.x0[idx], self.xt[idx]
```

**学習コードの書き方**

```python
from codes.node_fno_demo import ODEFunc, NeuralODEBlock

ode_records = load_ode_hf_dataset()
dataloader = DataLoader(HFODEDataset(ode_records), batch_size=32, shuffle=True)

state_dim = 2
node_func = ODEFunc(state_dim=state_dim, hidden_dim=64)
model = NeuralODEBlock(node_func, t_start=0.0, t_end=1.0, steps=20)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = torch.nn.MSELoss()

model.train()
for epoch in range(1, 21):
    epoch_loss = 0.0
    for batch_x0, batch_xt in dataloader:
        optimizer.zero_grad()
        pred_xt, _ = model(batch_x0)
        loss = criterion(pred_xt, batch_xt)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"[Neural ODE] Epoch {epoch:02d} - Loss: {epoch_loss / len(dataloader):.6f}")
```

---

**1.2 FNO 1D (`FNO1d`, `SpectralConv1d`)**

**データセット概要 & 取得方法**

1次元フーリエ・ニューラル・オペレーター（FNO 1D）は、空間グリッド上の入力関数 $u_0(x)$ とグリッド座標 $x$ を受け取り、時刻 $T$ における関数値 $u_T(x)$ を予測します。Hugging Face では `pdebench/PDEBench` の `1D_Burgers` や `1D_CFD` が標準的に適合します。

```python
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import numpy as np

class HFPDEBench1DDataset(Dataset):
    def __init__(self, split="train", grid_size=64, num_samples=200):
        # PDEBench 1D Burgers の取得
        ds = load_dataset("pdebench/PDEBench", "1D_Burgers", split=split, streaming=True)
        self.samples_x = []
        self.samples_y = []
        grid = np.linspace(0, 1, grid_size, endpoint=False)
        
        for item in ds.take(num_samples):
            # item["data"] は (Timesteps, Spatial_points)
            arr = np.array(item["data"])
            u0 = arr[0, :grid_size]   # 初期時刻 u(x, t=0)
            uT = arr[-1, :grid_size]  # 終端時刻 u(x, t=T)
            
            # 入力形状: (grid_size, 2) -> [u0(x), x_coordinate]
            feat_in = np.stack([u0, grid], axis=-1)
            feat_out = uT[:, None] # (grid_size, 1)
            
            self.samples_x.append(feat_in)
            self.samples_y.append(feat_out)

    def __len__(self):
        return len(self.samples_x)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.samples_x[idx], dtype=torch.float32),
            torch.tensor(self.samples_y[idx], dtype=torch.float32),
        )
```

**学習コードの書き方**

```python
from codes.node_fno_demo import FNO1d

train_ds = HFPDEBench1DDataset(split="train", grid_size=64, num_samples=200)
dataloader = DataLoader(train_ds, batch_size=16, shuffle=True)

model = FNO1d(modes=16, width=64, in_dim=2, out_dim=1)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
criterion = torch.nn.MSELoss()

model.train()
for epoch in range(1, 21):
    epoch_loss = 0.0
    for batch_x, batch_y in dataloader: # batch_x: (B, 64, 2), batch_y: (B, 64, 1)
        optimizer.zero_grad()
        pred = model(batch_x)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"[FNO 1D] Epoch {epoch:02d} - Loss: {epoch_loss / len(dataloader):.6f}")
```

---

**2. `sequence_models_demo.py` のモデル**

**2.1 Conformer (`ConformerClassifier`)**

**データセット概要 & 取得方法**

`ConformerClassifier` は、入力 `(B, seq_len=100, feature_dim=80)` の Log-Mel スペクトログラム特徴量を受け取り、10クラスのクラス分類を行います。  
Hugging Face の `speech_commands` (v0.02) を使用し、音声波形から `torchaudio.transforms.MelSpectrogram` で 80次元の Mel 特徴量を抽出します。

```python
import torch
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

class HFSpeechCommandsDataset(Dataset):
    def __init__(self, target_classes=None, seq_len=100, n_mels=80, max_samples=300):
        if target_classes is None:
            # 10クラスの代表的なコマンド
            self.target_classes = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
        else:
            self.target_classes = target_classes
            
        self.label_map = {cls: idx for idx, cls in enumerate(self.target_classes)}
        self.mel_transform = T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=160, n_mels=n_mels)
        self.seq_len = seq_len
        
        # Hugging Face から音声コマンドデータセットをストリーミング取得
        ds = load_dataset("google/speech_commands", "v0.02", split="train", streaming=True)
        self.data = []
        
        for sample in ds:
            label = sample["label"]
            # クラスフィルタリング
            if isinstance(label, int):
                label_name = ds.features["label"].int2str(label)
            else:
                label_name = str(label)
                
            if label_name in self.label_map:
                waveform = torch.tensor(sample["audio"]["array"], dtype=torch.float32).unsqueeze(0)
                mel = self.mel_transform(waveform).squeeze(0).transpose(0, 1) # (T, n_mels=80)
                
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
```

**学習コードの書き方**

```python
from codes.sequence_models_demo import ConformerClassifier

train_dataset = HFSpeechCommandsDataset(max_samples=256)
dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)

model = ConformerClassifier(in_features=80, d_model=80, num_classes=10)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
criterion = torch.nn.CrossEntropyLoss()

model.train()
for epoch in range(1, 6):
    total_loss, correct = 0.0, 0
    for batch_x, batch_y in dataloader: # batch_x: (B, 100, 80), batch_y: (B,)
        optimizer.zero_grad()
        out = model(batch_x)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct += (out.argmax(dim=-1) == batch_y).sum().item()
    acc = correct / len(train_dataset)
    print(f"[Conformer] Epoch {epoch:02d} - Loss: {total_loss / len(dataloader):.4f} - Acc: {acc:.2%}")
```

---

**2.2 時系列予測モデル群 (`PatchTST`, `iTransformer`, `TimesNet`, `Mamba`)**

`PatchTST`, `iTransformer`, `TimesNet`, `MambaForecaster` は、すべて同一の多変量時系列予測の入出力インターフェースを共有しています：
- 入力 Shape: `(B, seq_len=96, num_variates=7)`
- 正解 Shape: `(B, pred_len=24, num_variates=7)`

**データセット概要 & 取得方法**

Hugging Face に登録されている `alexthe/ETT` リポジトリ（Electricity Transformer Temperature）は、変量数7（`HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`）となっており、デモコードの `num_variates=7` 設定にそのまま完全に合致するため最適です。

```python
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from sklearn.preprocessing import StandardScaler

class HFETTTimeSeriesDataset(Dataset):
    def __init__(self, repo_id="alexthe/ETT", split="ETTh1", seq_len=96, pred_len=24):
        # Hugging FaceからETT (Electricity Transformer Temperature) データをロード
        # ETTh1: 1時間刻み、7変量 (HUFL, HULL, MUFL, MULL, LUFL, LULL, OT)
        raw_ds = load_dataset(repo_id, split=split)
        df = pd.DataFrame(raw_ds)
        
        # 日時列を除いた7変量を抽出
        feature_cols = [c for c in df.columns if c not in ["date", "date_time", "index"]]
        values = df[feature_cols].values # (Total_timesteps, 7)
        
        # 標準化
        self.scaler = StandardScaler()
        norm_values = self.scaler.fit_transform(values)
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        
        # スライディングウィンドウの作成
        x_list, y_list = [], []
        window_size = seq_len + pred_len
        for i in range(len(norm_values) - window_size + 1):
            x_list.append(norm_values[i : i + seq_len])
            y_list.append(norm_values[i + seq_len : i + window_size])
            
        self.x = torch.tensor(x_list, dtype=torch.float32) # (Samples, seq_len, 7)
        self.y = torch.tensor(y_list, dtype=torch.float32) # (Samples, pred_len, 7)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
```

**各モデルの学習コードの書き方**

```python
from codes.sequence_models_demo import (
    PatchTSTForecaster,
    iTransformerForecaster,
    TimesNetForecaster,
    MambaForecaster,
)

# 1. データのロード (ETTh1, 7変量)
dataset = HFETTTimeSeriesDataset(split="ETTh1", seq_len=96, pred_len=24)
train_size = int(len(dataset) * 0.8)
train_subset, test_subset = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])
dataloader = DataLoader(train_subset, batch_size=32, shuffle=True)

# 2. 対象モデルのインスタンス化（試したいモデルを切り替え）
models = {
    "PatchTST": PatchTSTForecaster(
        seq_len=96, patch_len=16, stride=8, num_variates=7, d_model=64, pred_len=24
    ),
    "iTransformer": iTransformerForecaster(
        seq_len=96, num_variates=7, d_model=64, pred_len=24
    ),
    "TimesNet": TimesNetForecaster(
        seq_len=96, period=24, num_variates=7, d_model=32, pred_len=24 # 1時間刻みデータのため period=24 (24h) が適合
    ),
    "Mamba": MambaForecaster(
        seq_len=96, num_variates=7, d_model=64, pred_len=24
    )
}

criterion = torch.nn.MSELoss()

# 3. 共通学習パイプラインの実行
for name, model in models.items():
    print(f"\n--- Training {name} on HF ETT Dataset ---")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    model.train()
    
    for epoch in range(1, 4):
        running_loss = 0.0
        for batch_x, batch_y in dataloader: # (B, 96, 7), (B, 24, 7)
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        print(f"  Epoch [{epoch}/3] - MSE Loss: {running_loss / len(dataloader):.5f}")
```

---

**3. 実装・検証時のポイント**

1. **多変量時系列の次元数一致**:
   - `PatchTST`, `iTransformer`, `TimesNet`, `Mamba` はいずれも `num_variates` パラメータを持ちます。Hugging Face の `alexthe/ETT` (`ETTh1` / `ETTh2` / `ETTm1` / `ETTm2`) は7変量で定義されているため、デモコードのデフォルトハイパーパラメータを変更せずに直接接続可能です。変量数が異なるデータセット（例: `weather`: 21変量, `electricity`: 321変量）を使用する場合は、モデル初期化時の `num_variates` を渡す変量数に合わせて調整してください。
2. **TimesNet の周期（`period`）設定**:
   - `TimesNetForecaster` では `seq_len // period` の分割を行うため、`seq_len` が `period` で割り切れる必要があります。ETTh1（1時間刻み）であれば `period=24`（24時間周期、`96 // 24 = 4`）の設定が理論的にも構造的にも整合します。
3. **ストリーミング取得の活用**:
   - `pdebench/PDEBench` や `google/speech_commands` などの大容量データセットは、`load_dataset(..., streaming=True)` を用いてストリーミング読み込みすることで、ローカルストレージの消費を抑えながら高速に学習ループへ投入できます。
4. **標準化（Scaling）**:
   - 特に時系列予測モデルおよび物理モデル（FNO/Neural ODE）では、入力値のスケールが損失収束に直結するため、上記コードのように `StandardScaler` や各チャネルの正規化を適用してからモデルに入力することを推奨します。

---

以上の手順により、Hugging Face Hub から実際のオープンデータセットを取得し、`codes/node_fno_demo.py` および `codes/sequence_models_demo.py` のモデルにシームレスに適用して実験を進めることができます。