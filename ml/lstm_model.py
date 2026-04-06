import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── LSTM autoencoder for sequence anomaly detection ───────────────
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32,
                 num_layers: int = 2):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size,
                               num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, input_size,
                               num_layers, batch_first=True)

    def forward(self, x):
        enc_out, (h, c) = self.encoder(x)
        # use final hidden state as bottleneck
        bottleneck = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(bottleneck)
        return dec_out


class LSTMScorer:
    def __init__(self, seq_len: int = 10):
        self.seq_len = seq_len
        self.model   = None
        self.vocab   = None

    def _encode_events(self, events: list[str]) -> list[int]:
        return [self.vocab.get(e, 0) for e in events]

    def build_vocab(self, df: pd.DataFrame):
        unique = df["event"].unique().tolist()
        self.vocab = {e: i+1 for i, e in enumerate(unique)}
        self.vocab_size = len(unique) + 1

    def build_sequences(self, df: pd.DataFrame) -> np.ndarray:
        seqs = []
        for _, udf in df.groupby("user_id"):
            evs = self._encode_events(
                udf.sort_values("timestamp")["event"].tolist())
            for i in range(len(evs) - self.seq_len):
                seqs.append(evs[i:i + self.seq_len])
        return np.array(seqs, dtype=np.float32)

    def train(self, df: pd.DataFrame, epochs: int = 5):
        self.build_vocab(df)
        seqs = self.build_sequences(df)
        if len(seqs) == 0:
            print("Not enough sequences to train LSTM.")
            return

        # one-hot encode
        X = np.zeros((len(seqs), self.seq_len, self.vocab_size),
                     dtype=np.float32)
        for i, seq in enumerate(seqs):
            for t, idx in enumerate(seq):
                X[i, t, int(idx)] = 1.0

        dataset = TensorDataset(torch.tensor(X))
        loader  = DataLoader(dataset, batch_size=32, shuffle=True)

        self.model = LSTMAutoencoder(self.vocab_size)
        optimizer  = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        criterion  = nn.MSELoss()

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self.model(batch)
                loss  = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"  Epoch {epoch+1}/{epochs} — loss: {total_loss/len(loader):.4f}")

        torch.save(self.model.state_dict(), "data/lstm_model.pt")
        print("✅ LSTM model saved → data/lstm_model.pt")

    def score_user(self, user_df: pd.DataFrame) -> float:
        if self.model is None:
            return 0.0
        evs  = self._encode_events(
            user_df.sort_values("timestamp")["event"].tolist())
        if len(evs) < self.seq_len:
            return 0.0

        scores = []
        self.model.eval()
        with torch.no_grad():
            for i in range(len(evs) - self.seq_len):
                seq = evs[i:i + self.seq_len]
                X   = np.zeros((1, self.seq_len, self.vocab_size),
                               dtype=np.float32)
                for t, idx in enumerate(seq):
                    X[0, t, int(idx)] = 1.0
                xt    = torch.tensor(X)
                recon = self.model(xt)
                loss  = nn.MSELoss()(recon, xt).item()
                scores.append(loss)
        return float(np.mean(scores)) if scores else 0.0


if __name__ == "__main__":
    df     = pd.read_csv("data/user_activity_logs.csv")
    scorer = LSTMScorer(seq_len=10)
    print("Training LSTM autoencoder...")
    scorer.train(df, epochs=5)

    print("\n── LSTM reconstruction errors per user ─────────────────")
    for uid, udf in df.groupby("user_id"):
        score = scorer.score_user(udf)
        flag  = "← HIGH" if score > 0.1 else ""
        print(f"  {uid}: {score:.4f}  {flag}")