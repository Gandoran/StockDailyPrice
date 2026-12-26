import numpy as np
import torch.nn as nn


def create_sequences(X, prices, window_size=10):
    sequences = []
    labels = []
    for t in range(window_size, len(prices) - 1):
        seq = X[t - window_size : t]
        target = 1.0 if prices[t + 1] > prices[t] else 0.0
        sequences.append(seq)
        labels.append(target)

    X_seq = np.array(sequences, dtype=np.float32)
    y_seq = np.array(labels, dtype=np.float32)
    return X_seq, y_seq


class PriceLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        logit = self.fc(last_hidden)
        return logit.squeeze(-1)