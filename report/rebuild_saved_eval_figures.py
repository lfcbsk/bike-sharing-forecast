"""Rebuild test figures from the saved main Bahdanau checkpoint, without retraining."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import Config
from src.data_processing import prepare_data
from src.dataset import build_dataloaders
from src.evaluate import predict_dataset
from src.model import Seq2SeqAttentionForecaster


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/figures"
torch.set_num_threads(2)
cfg = Config(device="cpu")
data = prepare_data(cfg)
_, _, loader = build_dataloaders(data, cfg)
metadata = json.loads((ROOT / "outputs/checkpoints/best_seq2seq_attention.json").read_text())
model = Seq2SeqAttentionForecaster(**metadata["model"])
model.load_state_dict(torch.load(ROOT / "outputs/checkpoints/best_seq2seq_attention.pt", map_location="cpu", weights_only=True))
truth, pred, attention = predict_dataset(model, loader, data["target_scaler"], torch.device("cpu"))

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for axis, horizon in zip(axes, (0, 4)):
    axis.plot(truth[:168, horizon], label="Observed", color="#254b72", linewidth=1.6)
    axis.plot(pred[:168, horizon], label="Forecast", color="#b55131", linewidth=1.4)
    axis.set(ylabel="Rentals per hour", title=f"Forecast horizon t+{horizon + 1}")
    axis.grid(alpha=.2)
    axis.legend(frameon=False, loc="upper right")
axes[-1].set_xlabel("Valid test forecast origin index")
fig.tight_layout()
fig.savefig(OUT / "forecast_comparison.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.7))
image = ax.imshow(attention.mean(axis=0), cmap="viridis", aspect="auto")
ax.set(xticks=range(24), xticklabels=[str(i) for i in range(-23, 1)],
       yticks=range(5), yticklabels=[f"t+{i}" for i in range(1, 6)],
       xlabel="Historical hour relative to last observation", ylabel="Forecast horizon",
       title="Mean attention weight across test origins")
fig.colorbar(image, ax=ax, label="Mean weight")
fig.tight_layout()
fig.savefig(OUT / "attention_heatmap.png", dpi=180)
plt.close(fig)
print(f"Rebuilt forecast and attention figures from {len(truth)} test origins")
