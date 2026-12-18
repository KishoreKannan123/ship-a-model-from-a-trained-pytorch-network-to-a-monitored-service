"""
Ship a Model: From a Trained PyTorch Network to a Monitored Service

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - set_seed
# ---- provided: the delivery data (do not edit)
import numpy as np

FEATURES = ["distance_km", "items", "hour", "driver_rating", "traffic_index", "rain"]


def load_deliveries(n=2400, seed=11, winter=0.0):
    """Past deliveries: six numbers per order, and 1 if it arrived late, 0 if on time.

    winter between 0 and 1 makes traffic heavier and rain more common, and rain matters more,
    the way it does in a winter month.
    """
    rs = np.random.RandomState(seed)
    distance = rs.gamma(2.0, 2.5, size=n)
    items = rs.randint(1, 12, size=n).astype(float)
    hour = rs.randint(8, 23, size=n).astype(float)
    rating = np.clip(rs.normal(4.6, 0.3, size=n), 1.0, 5.0)
    traffic = np.clip(rs.normal(0.4 + 0.3 * winter, 0.2, size=n), 0.0, 2.0)
    rain = (rs.rand(n) < 0.15 + 0.35 * winter).astype(float)
    rush = ((hour >= 17) & (hour <= 19)).astype(float)
    z = (-3.4 + 0.28 * distance + 0.06 * items + 1.4 * rush + 2.0 * traffic
         + (0.6 + 2.4 * winter) * rain - 1.2 * (rating - 4.6))
    late = (rs.rand(n) < 1.0 / (1.0 + np.exp(-z))).astype(np.int64)
    X = np.column_stack([distance, items, hour, rating, traffic, rain]).astype(np.float32)
    return X, late
# ---- end provided


import random
import torch


def set_seed(seed):
    """Seed Python's random, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# Step 2 - make_loader
import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X, y, batch_size=64, seed=0, shuffle=True):
    """DataLoader over float32 X and int64 y, shuffled by its own seeded generator."""
    dataset = TensorDataset(torch.as_tensor(X,dtype = torch.float32),torch.as_tensor(y,dtype = torch.int64))
    generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(dataset,batch_size=batch_size,generator = generator,shuffle = shuffle)
    return dataloader

# Step 3 - DeliveryNet
import torch
from torch import nn


class DeliveryNet(nn.Module):
    """MLP that standardizes raw inputs with stored mean/std buffers and returns 2 logits."""

    def __init__(self, mean, std, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.layers = nn.Sequential(nn.Linear(mean.shape[0],self.hidden),
                                    nn.ReLU(),
                                    nn.Linear(self.hidden,self.hidden),
                                    nn.ReLU(),
                                    nn.Linear(self.hidden,2))
        self.register_buffer("mean",torch.as_tensor(mean,dtype = torch.float32).clone())
        self.register_buffer('std',torch.as_tensor(std,dtype = torch.float32).clone())

    def forward(self, x):
        x = (x - self.mean)/self.std
        x = self.layers(x)
        return x

# Step 4 - train_model
import numpy as np
import torch
from torch import nn


def train_model(X, y, seed=0, epochs=8, lr=1e-2, batch_size=64, hidden=32):
    """Seeded training of a DeliveryNet; returns (model, per-epoch mean losses)."""
    set_seed(seed)

    mean, std = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
    model = DeliveryNet(mean=mean, std=std, hidden=hidden)
    dataloader = make_loader(X, y, batch_size, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        len_samples = 0
        for xb, yb in dataloader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            total_loss += loss.item() * xb.shape[0]
            len_samples += xb.shape[0]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        losses.append(total_loss / len_samples)

    return model, losses

# Step 5 - predict_proba
import numpy as np
import torch
import torch.nn.functional as F


def predict_proba(model, X):
    """Probability of class 1 for each row, as a NumPy array, in eval mode without gradients."""
    model.eval()
    device = 'cpu'

    with torch.no_grad():
        tensor_x = torch.as_tensor(X, dtype=torch.float32, device=device)
        logits = model(tensor_x)
        probs = F.softmax(logits, dim=1)
        return probs[:, 1].cpu().numpy()

# Step 6 - validate_request
def validate_request(payload):
    """(row, []) for a valid request, (None, errors) otherwise."""
    errors = []

    unknown_fields = []

    fields = ['distance_km', 'items', 'hour', 'driver_rating','traffic_index', 'rain']

    ranges = {'distance_km':[0,100],'driver_rating':[1,5],'traffic_index':[0,2],'items':[1,50],'hour':[0,23],'rain':[0,1]}
        
    for field in fields:
        if(field not in payload or payload[field] is None):
            errors.append(f'missing: {field}')
        elif(isinstance(payload[field],bool) or (not isinstance(payload[field],int) and not isinstance(payload[field],float))):
            errors.append(f'not a number: {field}')
        elif(field in ['items','hour','rain'] and (payload[field]!=int(payload[field]) or payload[field]<0)):
            errors.append(f'not a whole number: {field}')
        elif(payload[field]>ranges[field][1] or payload[field]<ranges[field][0]):
            errors.append(f'out of range: {field}')
    
    for k in sorted(set(payload) - set(fields)):
        errors.append(f'unknown field: {k}')
    
    if(not errors):
        return [float(payload[field]) for field in fields],errors
    else:
        return None,errors

# Step 7 - save_artifact
import io
import torch


def save_artifact(model, metadata):
    """Bytes holding the state dict, the hidden width and the metadata."""
    save_dict = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "hidden": model.hidden,
        "metadata": metadata,
    }
    buffer = io.BytesIO()
    torch.save(save_dict, buffer)
    return buffer.getvalue()

# Step 8 - load_artifact
import io
import torch


def load_artifact(blob):
    """Rebuild a DeliveryNet from save_artifact bytes; return (model in eval mode, metadata)."""
    checkpoint = torch.load(io.BytesIO(blob), weights_only=False)
    state_dict = checkpoint["state_dict"]
    hidden = checkpoint["hidden"]
    metadata = checkpoint["metadata"]

    mean = state_dict["mean"]
    std = state_dict["std"]

    model = DeliveryNet(mean, std, hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata

# Step 9 - export_model
import io
import torch


def export_model(model, example_input):
    """Trace the model in eval mode and return TorchScript bytes."""
    model.eval()
    device = next(model.parameters(), torch.empty(0)).device
    if device.type != "cpu" or (
        isinstance(example_input, torch.Tensor) and example_input.device != device
    ):
        example_input = (
            example_input.to(device)
            if isinstance(example_input, torch.Tensor)
            else example_input
        )

    with torch.no_grad():
        traced = torch.jit.trace(model, example_input)

    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    return buffer.getvalue()

# Step 10 - batch_predict
import numpy as np
import torch


def batch_predict(model, rows, max_batch=32):
    """(probs in request order, number of forward passes), chunks of at most max_batch."""
    num_forward_passes = 0
    result = []
    with torch.no_grad():
        for i in range(0,len(rows),max_batch):
            X = torch.tensor(rows[i:i+max_batch])
            result+=predict_proba(model,X).tolist()
            num_forward_passes+=1
    return result,num_forward_passes

# Step 11 - quantize_weights
import copy
import torch
from torch import nn

def quantize_weights(model, bits=8):
    q_model = copy.deepcopy(model)
    L = (2 ** (bits - 1) - 1)
    float_size = 0
    quantized_size = 0
    accounted_param_ids = set()

    with torch.no_grad():
        for module in q_model.modules():
            if isinstance(module, nn.Linear):
                w = module.weight
                w_fp32_bytes = w.numel() * 4
                float_size += w_fp32_bytes
                accounted_param_ids.add(id(w))

                scale = w.abs().amax(dim=1, keepdim=True) / L
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))

                q = torch.clamp(torch.round(w / scale), -L, L) * scale
                w.copy_(q)

                quantized_size += (w.numel() * bits + 7) // 8
                quantized_size += w.shape[0] * 4  # per-row FP32 scales

                if module.bias is not None:
                    b = module.bias
                    b_bytes = b.numel() * 4
                    float_size += b_bytes
                    quantized_size += b_bytes
                    accounted_param_ids.add(id(b))

        # Count any remaining non-Linear parameters (e.g., LayerNorm, embeddings) once
        for p in q_model.parameters():
            if id(p) not in accounted_param_ids:
                p_bytes = p.numel() * 4
                float_size += p_bytes
                quantized_size += p_bytes
                accounted_param_ids.add(id(p))

    size = {
        'float_bytes': float_size,
        'quantized_bytes': quantized_size,
        'ratio': round(float_size / quantized_size, 2) if quantized_size else 0.0,
    }
    return q_model, size

# Step 12 - drift_report (not yet solved)
# TODO: implement

# Step 13 - shadow_compare (not yet solved)
# TODO: implement

