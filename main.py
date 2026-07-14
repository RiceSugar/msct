from __future__ import annotations
import argparse
import time
from pathlib import Path
import pandas as pd
import torch
from models import MODEL_REGISTRY
from training import run_once, save_plots, save_summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_REGISTRY),
                        default=list(MODEL_REGISTRY))
    parser.add_argument("--horizons", nargs="+", type=int, choices=[90, 365], default=[90, 365])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--input-len", type=int, default=90)
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable. Use --allow-cpu only for debugging.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = pd.read_csv(args.train, parse_dates=["date"]).set_index("date")
    test = pd.read_csv(args.test, parse_dates=["date"]).set_index("date")
    data = pd.concat([train, test]).sort_index()
    if data.index.has_duplicates:
        raise ValueError("train.csv and test.csv contain duplicate dates")
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    seeds = list(range(2026, 2026 + args.runs)); results = []; started = time.time()
    print("Device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    for horizon in args.horizons:
        if len(test) < horizon:
            raise ValueError(f"test.csv has {len(test)} days; horizon={horizon} cannot be evaluated")
        for model_name in args.models:
            for seed in seeds:
                result = run_once(model_name, horizon, seed, data, args, device, output)
                results.append(result); print(result, flush=True)
    summary = save_summary(results, output, args, device, started)
    if set(args.models) == set(MODEL_REGISTRY) and set(args.horizons) == {90, 365}:
        save_plots(output, args.runs, seeds)
    print(summary)


if __name__ == "__main__":
    main()
