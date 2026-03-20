import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os
import pandas as pd

# Example: Load radar data (replace with your dataset)
data = pd.read_csv("radar_data.csv")  # Columns: time, velocity, azimuth, elevation
values = data[["velocity", "azimuth", "elevation"]].values

# Normalize data
scaler_minmax = MinMaxScaler()
scaled_data = scaler_minmax.fit_transform(values)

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


# --- Memory Config ---
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
torch.backends.cuda.enable_flash_sdp(True)  # Enable FlashAttention if available

# --- Model Definition ---
class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=3, d_model=32, nhead=4, num_layers=1, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dropout=dropout,
            batch_first=True  # More memory-efficient
        )
        self.fc = nn.Linear(d_model, input_dim)

    def forward(self, src, tgt):
        src = self.embedding(src) * (self.d_model ** 0.5)
        src = self.pos_encoder(src)
        tgt = self.embedding(tgt) * (self.d_model ** 0.5)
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

# --- Training Setup ---
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = TimeSeriesTransformer().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
scaler = torch.amp.GradScaler('cuda')  # Mixed precision
criterion = nn.MSELoss()

# --- Memory-Friendly Training Loop ---
batch_size = 8  # Reduced from default
grad_accum_steps = 4  # Simulates batch_size=32

for epoch in range(10):
    model.train()
    epoch_loss = 0
    
    for i in range(0, len(X_train), batch_size):
        src = X_train[i:i+batch_size].to(device)  # (batch, seq_len, features)
        tgt = y_train[i:i+batch_size].to(device)
        
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            output = model(src, tgt[:, :-1])  # Teacher forcing
            loss = criterion(output, tgt[:, 1:]) / grad_accum_steps
        
        scaler.scale(loss).backward()
        
        if (i + 1) % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        epoch_loss += loss.item() * grad_accum_steps
        print(f"\rEpoch {epoch} Batch {i}/{len(X_train)} | Loss: {loss.item():.4f}", end="")
    
    print(f"\nEpoch {epoch} | Avg Loss: {epoch_loss/len(X_train):.4f}")
    torch.cuda.empty_cache()

# --- Inference ---
model.eval()
with torch.no_grad(), torch.amp.autocast(device_type='cuda', dtype=torch.float16):
    predictions = model(X_test.to(device), y_test[:, :-1].to(device))
    predictions = predictions.cpu().numpy()
    print("Predictions shape:", predictions.shape)
    
# Save the entire model (architecture + weights)
torch.save(model, 'radar_transformer.pth')



# Scaler save:
from joblib import dump
dump(scaler_minmax, 'scaler.joblib')

# Alternative: Save only state_dict (recommended)
# torch.save({
#     'model_state_dict': model.state_dict(),
#     'scaler_state': scaler_minmax.__dict__,
#     'config': {
#         'input_dim': 3,
#         'd_model': 32,
#         'nhead': 4,
#         'num_layers': 1
#     }
# }, 'radar_transformer_full.pth')
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_state': {
        'min_': scaler_minmax.min_,
        'scale_': scaler_minmax.scale_,
        'data_min_': scaler_minmax.data_min_,
        'data_max_': scaler_minmax.data_max_,
        'data_range_': scaler_minmax.data_range_
    },
    'config': {
        'input_dim': 3,
        'd_model': 32,
        'nhead': 4,
        'num_layers': 1
    }
}, 'radar_transformer_full.pth')

