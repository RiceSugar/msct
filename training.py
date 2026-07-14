from __future__ import annotations
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from models import MODEL_REGISTRY

TARGET = "global_active_power"
FEATURES = [
    "global_active_power", "global_reactive_power", "voltage", "global_intensity",
    "sub_metering_1", "sub_metering_2", "sub_metering_3", "sub_metering_remainder",
    "RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU", "rr_daily",
    "dow_sin", "dow_cos", "year_sin", "year_cos",
]


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_arrays(data: pd.DataFrame, horizon: int, input_len: int):
    test_start = len(data) - horizon
    x_scaler = StandardScaler().fit(data.iloc[:test_start][FEATURES])
    y_scaler = StandardScaler().fit(data.iloc[:test_start][[TARGET]])
    x_all = x_scaler.transform(data[FEATURES]).astype(np.float32)
    y_all = y_scaler.transform(data[[TARGET]]).ravel().astype(np.float32)
    x_train, y_train = [], []
    for target_start in range(input_len, test_start - horizon + 1):
        x_train.append(x_all[target_start-input_len:target_start])
        y_train.append(y_all[target_start:target_start+horizon])
    if not x_train:
        raise ValueError(f"Not enough data to build training samples for horizon={horizon}")
    return (
        np.asarray(x_train), np.asarray(y_train),
        x_all[test_start-input_len:test_start][None],
        data.iloc[test_start:][TARGET].to_numpy(np.float32),
        data.index[test_start:], y_scaler,
    )


def run_once(model_name: str, horizon: int, seed: int, data: pd.DataFrame,
             args, device: torch.device, output: Path) -> dict:
    seed_everything(seed)
    x, y, x_test, y_test, dates, y_scaler = make_arrays(data, horizon, args.input_len)
    validation_start = max(1, int(len(x) * 0.9))
    dataset = TensorDataset(torch.from_numpy(x[:validation_start]),
                            torch.from_numpy(y[:validation_start]))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=generator, pin_memory=True)
    model = MODEL_REGISTRY[model_name](
        x.shape[-1], horizon, args.hidden_dim, args.input_len
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()
    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        model.eval()
        with torch.no_grad():
            if validation_start < len(x):
                prediction = model(torch.from_numpy(x[validation_start:]).to(device))
                validation_loss = criterion(
                    prediction, torch.from_numpy(y[validation_start:]).to(device)
                ).item()
            else:
                validation_loss = loss.item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        scaled = model(torch.from_numpy(x_test).to(device)).cpu().numpy().reshape(-1, 1)
    forecast = y_scaler.inverse_transform(scaled).ravel()
    mse = float(np.mean((forecast - y_test) ** 2))
    mae = float(np.mean(np.abs(forecast - y_test)))
    pd.DataFrame({"date": dates, "actual": y_test, "prediction": forecast}).to_csv(
        output / f"prediction_{model_name}_{horizon}_seed{seed}.csv", index=False
    )
    torch.save({"state_dict": model.state_dict(), "features": FEATURES,
                "model": model_name, "horizon": horizon, "input_len": args.input_len},
               output / f"model_{model_name}_{horizon}_seed{seed}.pt")
    return {"model": model_name, "horizon": horizon, "seed": seed,
            "mse": mse, "mae": mae, "epochs": epoch}


def save_summary(results: list[dict], output: Path, args, device: torch.device, started: float):
    raw = pd.DataFrame(results)
    raw.to_csv(output / "metrics_raw.csv", index=False)
    summary = raw.groupby(["model", "horizon"])[["mse", "mae"]].agg(["mean", "std"])
    summary.to_csv(output / "metrics_summary.csv")
    (output / "run_info.json").write_text(json.dumps({
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seconds": time.time() - started,
        "arguments": vars(args),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def save_plots(output: Path, runs: int, seeds: list[int]):
    import matplotlib.pyplot as plt
    for horizon in (90, 365):
        figure, axis = plt.subplots(figsize=(13, 5))
        actual_drawn = False
        for model_name in MODEL_REGISTRY:
            frames = [pd.read_csv(
                output / f"prediction_{model_name}_{horizon}_seed{seed}.csv",
                parse_dates=["date"]
            ) for seed in seeds]
            if not actual_drawn:
                axis.plot(frames[0].date, frames[0].actual, color="black", label="actual")
                actual_drawn = True
            mean_forecast = np.mean([frame.prediction.to_numpy() for frame in frames], axis=0)
            axis.plot(frames[0].date, mean_forecast, label=model_name)
        axis.set(title=f"{horizon}-day forecast ({runs} runs mean)", xlabel="date",
                 ylabel="daily global active power sum")
        axis.legend(); figure.tight_layout()
        figure.savefig(output / f"forecast_{horizon}.png", dpi=180)
        plt.close(figure)
