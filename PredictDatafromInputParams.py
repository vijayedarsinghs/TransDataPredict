import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import MinMaxScaler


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
# Loading the Model for Real-Time Inference
# Load checkpoint

checkpoint = torch.load('radar_transformer_full.pth',weights_only=False)
# Restore scaler
from joblib import load
scaler = load('scaler.joblib')

# scaler = MinMaxScaler()
# scaler.__dict__ = checkpoint['scaler_state']


# Rebuild model architecture
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = TimeSeriesTransformer(
    input_dim=checkpoint['config']['input_dim'],
    d_model=checkpoint['config']['d_model'],
    nhead=checkpoint['config']['nhead'],
    num_layers=checkpoint['config']['num_layers']
).to(device)
model.load_state_dict(checkpoint['model_state_dict'])



#  Proper scaler restoration
# scaler = MinMaxScaler()
# scaler.min_ = checkpoint['scaler_state']['min_']
# scaler.scale_ = checkpoint['scaler_state']['scale_']
# scaler.data_min_ = checkpoint['scaler_state']['data_min_']
# scaler.data_max_ = checkpoint['scaler_state']['data_max_']
# scaler.data_range_ = checkpoint['scaler_state']['data_range_']

# Verify scaler
assert hasattr(scaler, 'scale_'), "Scaler not properly restored. Missing 'scale_' attribute."
def verify_scaler(scaler):
    required_attrs = ['scale_', 'min_', 'data_min_', 'data_max_']
    for attr in required_attrs:
        if not hasattr(scaler, attr):
            raise ValueError(f"Scaler missing required attribute: {attr}")
            
verify_scaler(scaler)

#  Real-Time Prediction Pipeline
def real_time_predict(model, recent_data, seq_length=60, pred_length=10):
    """
    recent_data: numpy array of shape [N, 3] (N >= seq_length)
    """
    model.eval()

    # 1. Normalize
    recent_scaled = scaler.transform(recent_data[-seq_length:])  # Use last 60 points
    
    # 2. Create input sequence
    input_seq = torch.FloatTensor(recent_scaled).unsqueeze(0).to(device)  # [1, 60, 3]
    
    # 3. Autoregressive prediction loop
    predictions = []
    with torch.no_grad(), torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        for _ in range(pred_length):
            # Predict next step (use dummy tgt after first step)
            if len(predictions) == 0:
                tgt = input_seq[:, -1:, :]  # Last known point
            else:
                tgt = torch.cat([tgt, pred], dim=1)
            
            pred = model(input_seq, tgt)
            predictions.append(pred[:, -1:, :])
    
    # 4. Combine and denormalize
    pred_sequence = torch.cat(predictions, dim=1).cpu().numpy()  # [1, 10, 3]
    return scaler.inverse_transform(pred_sequence[0])

# Testing with Live Data
live_buffer = np.zeros((60, 3))  # Maintain rolling window

def update_and_predict(new_measurement):
    """
    new_measurement: numpy array [velocity, azimuth, elevation]
    """
    global live_buffer
    
    # Update buffer (FIFO)
    live_buffer = np.roll(live_buffer, -1, axis=0)
    live_buffer[-1] = new_measurement
    
    # Predict next 10 steps
    if len(live_buffer) >= 60:  # Only predict when buffer full
        return real_time_predict(model, live_buffer)
    else:
        return None

# Example usage
new_data_point = np.array([0.5, 45.2, 12.8])  # Mock sensor reading
predictions = update_and_predict(new_data_point)  # Shape: [10, 3]
print("Predictions for next 10 steps:", predictions)