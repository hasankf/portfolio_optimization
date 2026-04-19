"""import torch
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class FinanceDataset(Dataset):
    def __init__(self, csv_path: str, seq_len: int = 30):
        self.seq_len = seq_len

        # 1. Load CSV
        df = pd.read_csv(csv_path)

        # 2. Keep only required columns
        cols = ['Close', 'Volume', 'Open', 'High', 'Low']
        df = df[cols]

        # 3. Handle missing values (NO dropna)
        df = df.ffill().bfill()

        # 4. Convert prices → RETURNS (CRITICAL for finance)
        # % change: (today - yesterday) / yesterday
        returns = df.pct_change().dropna()

        # 5. Normalize (on returns, not prices)
        self.scaler = StandardScaler()
        self.data = self.scaler.fit_transform(returns.values)

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, index):
        # Past window (input to Transformer)
        x = self.data[index : index + self.seq_len]

        # Future step (used for loss later)
        y = self.data[index + self.seq_len]

        return {
            "encoder_input": torch.tensor(x, dtype=torch.float32),
            "label": torch.tensor(y, dtype=torch.float32)
        }"""