"""Compare the saved Bahdanau model with a validation-tuned Ridge baseline."""

import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

from src.config import Config
from src.data_processing import prepare_data
from src.dataset import build_dataloaders
from src.evaluate import predict_dataset
from src.metrics import evaluate_seq2seq_predictions
from src.model import Seq2SeqAttentionForecaster


def score(y, prediction):
    result = evaluate_seq2seq_predictions(y, prediction)
    return {key: result["overall"][key] for key in ("MAE", "RMSE", "R2")}


def origin_rows(data, input_len, pred_len, split_start, split_end):
    """Reconstruct target rows in the same order as prepare_data windows."""
    times = pd.to_datetime(data["dteday"]) + pd.to_timedelta(data["hr"], unit="h")
    rows = []
    for start in range(split_start - input_len, split_end - input_len - pred_len + 1):
        end = start + input_len + pred_len
        if times.iloc[start:end].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            rows.append(np.arange(start + input_len, end))
    return np.asarray(rows)


def group_row(name, mask, truth, predictions):
    values = {"group": name, "n_predictions": int(mask.sum())}
    for model_name, prediction in predictions.items():
        error = prediction[mask] - truth[mask]
        values[f"{model_name}_mae"] = float(np.abs(error).mean())
        values[f"{model_name}_bias"] = float(error.mean())
    return values


def main():
    output = ROOT / "outputs" / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((ROOT / "outputs/checkpoints/best_seq2seq_attention.json").read_text(encoding="utf-8"))
    data_path = ROOT / metadata["data_path"]
    checkpoint = ROOT / "outputs/checkpoints" / metadata["checkpoint"]
    for path, expected in ((data_path, metadata["data_sha256"]), (checkpoint, metadata["checkpoint_sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Saved model or data hash differs: {path}")
    prep = metadata["preprocessing"]
    model_settings = metadata["model"]
    cfg = Config(data_path=data_path, input_len=prep["input_len"], pred_len=model_settings["pred_len"],
                 hidden_size=model_settings["hidden_size"], num_layers=model_settings["num_layers"],
                 dropout=model_settings["dropout"], attention_type=model_settings["attention_type"],
                 device="cpu")
    prepared = prepare_data(cfg)
    if prepared["feature_cols"] != metadata["feature_cols"]:
        raise ValueError("Feature order differs from saved checkpoint")
    _, _, test_loader = build_dataloaders(prepared, cfg)
    model = Seq2SeqAttentionForecaster(**model_settings)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    truth, lstm, _ = predict_dataset(model, test_loader, prepared["target_scaler"], torch.device("cpu"))

    x_train, _, y_train = prepared["train"]
    x_val, _, y_val = prepared["val"]
    x_test, _, y_test = prepared["test"]
    flatten = lambda x: x.reshape(len(x), -1).astype(np.float64)
    candidates = [0.1, 1.0, 10.0, 100.0, 1000.0]
    val_mse = {}
    for alpha in candidates:
        candidate = Ridge(alpha=alpha, solver="lsqr", tol=1e-8, max_iter=10000)
        candidate.fit(flatten(x_train), y_train)
        prediction = candidate.predict(flatten(x_val))
        val_mse[str(alpha)] = float(np.mean((prediction - y_val) ** 2))
    best_alpha = min(candidates, key=lambda alpha: val_mse[str(alpha)])
    ridge = Ridge(alpha=best_alpha, solver="lsqr", tol=1e-8, max_iter=10000)
    ridge.fit(flatten(x_train), y_train)
    ridge_scaled = ridge.predict(flatten(x_test))
    scaler = prepared["target_scaler"]
    ridge_prediction = np.clip(scaler.inverse_transform(ridge_scaled.reshape(-1, 1)).reshape(y_test.shape), 0, None)
    np.testing.assert_allclose(truth, scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape), atol=1e-3)

    data = pd.read_csv(data_path).sort_values(["dteday", "hr"]).reset_index(drop=True)
    split_start = int(len(data) * (cfg.train_ratio + cfg.val_ratio))
    rows = origin_rows(data, cfg.input_len, cfg.pred_len, split_start, len(data))
    assert rows.shape == truth.shape, (rows.shape, truth.shape)
    assert np.array_equal(data["cnt"].to_numpy()[rows], np.rint(truth).astype(int))
    target_hours = data["hr"].to_numpy()[rows]
    target_weekdays = data["weekday"].to_numpy()[rows]
    train_q75 = float(data["cnt"].iloc[:int(len(data) * cfg.train_ratio)].quantile(0.75))
    predictions = {"ridge": ridge_prediction, "lstm": lstm}
    groups = [group_row("all", np.ones(truth.shape, dtype=bool), truth, predictions)]
    groups += [group_row(f"horizon_{h+1}", np.broadcast_to(np.arange(cfg.pred_len) == h, truth.shape), truth, predictions)
               for h in range(cfg.pred_len)]
    groups += [group_row("rush_hours_7_9_17_19", np.isin(target_hours, [7, 8, 9, 17, 18, 19]), truth, predictions),
               group_row("other_hours", ~np.isin(target_hours, [7, 8, 9, 17, 18, 19]), truth, predictions),
               group_row("weekend", np.isin(target_weekdays, [0, 6]), truth, predictions),
               group_row("weekday", ~np.isin(target_weekdays, [0, 6]), truth, predictions),
               group_row("high_demand_above_train_q75", truth > train_q75, truth, predictions),
               group_row("other_demand", truth <= train_q75, truth, predictions)]
    with (output / "error_groups.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    times = pd.to_datetime(data["dteday"]) + pd.to_timedelta(data["hr"], unit="h")
    origin_mae = np.mean(np.abs(lstm - truth), axis=1)
    rush_origin = np.isin(target_hours, [7, 8, 9, 17, 18, 19]).any(axis=1)
    high_origin = (truth > train_q75).any(axis=1)
    case_indices = [
        ("largest_error_with_rush_hour", int(np.argmax(np.where(rush_origin, origin_mae, -np.inf)))),
        ("largest_error_without_rush_hour", int(np.argmax(np.where(~rush_origin, origin_mae, -np.inf)))),
        ("accurate_high_demand", int(np.argmin(np.where(high_origin, origin_mae, np.inf)))),
    ]
    cases = []
    for label, index in case_indices:
        cases.append({"case": label, "origin": str(times.iloc[rows[index, 0] - 1]),
                      "target_times": [str(value) for value in times.iloc[rows[index]]],
                      "actual": truth[index].round(1).tolist(),
                      "lstm": lstm[index].round(1).tolist(),
                      "ridge": ridge_prediction[index].round(1).tolist(),
                      "lstm_mae": float(origin_mae[index])})
    (output / "forecast_cases.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    summary = {"baseline": "Ridge direct multi-output, flattened 24x19 historical inputs",
               "selection": "minimum validation MSE on standardized targets; train-only fitting",
               "candidate_val_mse": val_mse, "selected_alpha": best_alpha,
               "train_count": len(x_train), "validation_count": len(x_val), "test_count": len(x_test),
               "train_demand_q75": train_q75, "ridge_test": score(truth, ridge_prediction),
               "saved_lstm_test": score(truth, lstm)}
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    for row in groups:
        print(row)


if __name__ == "__main__":
    main()
