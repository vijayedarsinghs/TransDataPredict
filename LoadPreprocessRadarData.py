import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Transformer

import os


# Example: Load radar data (replace with your dataset)
data = pd.read_csv("radar_data.csv")  # Columns: time, velocity, azimuth, elevation
values = data[["velocity", "azimuth", "elevation"]].values

# Normalize data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(values)

# Split into sequences (sliding window)
def create_sequences(data, seq_length, pred_length):
    X, y = [], []
    for i in range(len(data) - seq_length - pred_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length:i+seq_length+pred_length])
    return np.array(X), np.array(y)

seq_length = 60  # Input window (e.g., 60 timesteps)
pred_length = 10  # Forecast horizon (e.g., 10 steps ahead)
X, y = create_sequences(scaled_data, seq_length, pred_length)

# Train/test split
train_size = int(0.8 * len(X))
X_train, y_train = X[:train_size], y[:train_size]
X_test, y_test = X[train_size:], y[train_size:]

# Convert to PyTorch tensors
import torch
X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train)
X_test = torch.FloatTensor(X_test)
y_test = torch.FloatTensor(y_test)

# Vanilla Transformer Model
class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model, nhead, num_layers, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.transformer = Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dropout=dropout,
        )
        self.fc = nn.Linear(d_model, input_dim)

    def forward(self, src, tgt):
        # src: (seq_len, batch_size, input_dim)
        # tgt: (pred_len, batch_size, input_dim)
        src = self.embedding(src) * np.sqrt(self.d_model)
        src = self.pos_encoder(src)
        tgt = self.embedding(tgt) * np.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)
        output = self.transformer(src, tgt)
        return self.fc(output)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=7960):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# Training Loop
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == 'cuda':
    device = torch.device("cuda:0")  # Use GPU 1 if available
    
model = TimeSeriesTransformer(
    input_dim=3,  # velocity, azimuth, elevation
    d_model=32,
    nhead=4,
    num_layers=1,
).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Training
for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    src = X_train.permute(1, 0, 2).to(device)  # (seq_len, batch, features)
    tgt = y_train.permute(1, 0, 2).to(device)  # (pred_len, batch, features)
    output = model(src, tgt[:-1])  # Teacher forcing
    loss = criterion(output, tgt[1:])
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Inference
model.eval()
with torch.no_grad():
    src = X_test.permute(1, 0, 2).to(device)
    tgt = y_test.permute(1, 0, 2).to(device)
    predictions = model(src, tgt[:-1])
    predictions = predictions.permute(1, 0, 2).cpu().numpy()  # (batch, pred_len, features)
    predictions = scaler.inverse_transform(predictions)  # Denormalize
    print("Predictions shape:", predictions.shape)
    
    