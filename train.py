# train.py
from __future__ import annotations

from pathlib import Path
import math
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import get_config, get_weights_file_path
from model import build_portfolio_transformer  # rename this if your model.py uses a different factory name

# ----------------------------
# Dataset
# ----------------------------
@torch.no_grad()
def evaluate_equal_weight(loader, device):
    all_returns = []

    for batch in loader:
        future_returns = batch["label"].to(device)   # (B, N)
        n_assets = future_returns.size(-1)

        weights = torch.full_like(future_returns, 1.0 / n_assets)
        portfolio_returns = (weights * future_returns).sum(dim=-1)

        all_returns.append(portfolio_returns.cpu())

    all_returns = torch.cat(all_returns, dim=0)
    mean_ret = all_returns.mean().item()
    std_ret = all_returns.std(unbiased=False).clamp_min(1e-8).item()
    sharpe = mean_ret / std_ret

    return mean_ret, std_ret, sharpe


class SequenceDataset(Dataset):
    """
    x_data: scaled inputs
    y_data: raw future returns (NOT scaled)
    Both must have the same length and same row alignment.
    """
    def __init__(self, x_data, y_data, seq_len: int):
        if len(x_data) != len(y_data):
            raise ValueError("x_data and y_data must have the same length.")

        self.x_data = torch.tensor(x_data, dtype=torch.float32)
        self.y_data = torch.tensor(y_data, dtype=torch.float32)
        self.seq_len = seq_len

        
    def __len__(self):
        return len(self.x_data) - self.seq_len

    def __getitem__(self, idx):
        encoder_input = self.x_data[idx : idx + self.seq_len]
        label = self.y_data[idx + self.seq_len]  # next-step future returns
    
        return {
            "encoder_input": encoder_input,
            "label": label,
        }


# ----------------------------
# Data preparation
# ----------------------------
def load_market_frame(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").set_index("Date")

    numeric_df = df.select_dtypes(include=["number"]).copy()

    print("FINAL DATA SHAPE:", numeric_df.shape)
    print(numeric_df.head())

    if numeric_df.empty:
        raise ValueError(
            "No numeric columns found in the CSV. "
            "For portfolio training, use a merged multi-asset CSV where each column is an asset price series."
        )

    # If this looks like a single Yahoo Finance OHLCV file, stop early.
    # Portfolio optimization needs one column per asset, not OHLCV from one ticker.
    yahoo_like = {"open", "high", "low", "close", "adj close", "volume"}
    col_names = {c.lower() for c in numeric_df.columns.astype(str)}
    if col_names.issubset(yahoo_like):
        raise ValueError(
            "This CSV looks like a single-asset Yahoo Finance OHLCV file. "
            "For portfolio optimization, use a merged CSV with one column per asset price series."
        )

    numeric_df = numeric_df.ffill()
    numeric_df = numeric_df.dropna()

    return numeric_df


def build_datasets(csv_path: str, config: dict):
    seq_len = config["seq_len"]
    train_split = config["train_split"]
    val_split = config["val_split"]

    if train_split <= 0 or val_split <= 0 or train_split + val_split >= 1:
        raise ValueError("train_split and val_split must be positive and sum to less than 1.")

    prices = load_market_frame(csv_path)

    # Convert prices to returns. This is what the model should learn from.
    returns_df = prices.pct_change().dropna()

    n = len(returns_df)
    if n <= seq_len + 5:
        raise ValueError(
            f"Not enough data after returns conversion. Need more than seq_len={seq_len} rows."
        )

    train_end = int(n * train_split)
    val_end = int(n * (train_split + val_split))

    if train_end <= seq_len:
        raise ValueError(
            f"Training split too small. Need train rows > seq_len. "
            f"Got train_end={train_end}, seq_len={seq_len}."
        )

    # Keep a little history before validation/test so the first validation/test window has context.
    train_raw = returns_df.iloc[:train_end]
    val_raw = returns_df.iloc[max(0, train_end - seq_len) : val_end]
    test_raw = returns_df.iloc[max(0, val_end - seq_len) :]

    # IMPORTANT: fit scaler only on train data
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_raw.values)
    val_scaled = scaler.transform(val_raw.values)
    test_scaled = scaler.transform(test_raw.values)

    train_ds = SequenceDataset(train_scaled, train_raw.values, seq_len)
    val_ds = SequenceDataset(val_scaled, val_raw.values, seq_len)
    test_ds = SequenceDataset(test_scaled, test_raw.values, seq_len)

    num_assets = returns_df.shape[1]
    return train_ds, val_ds, test_ds, scaler, num_assets


# ----------------------------
# Model
# ----------------------------
def get_model(config: dict, num_assets: int):
    """
    Expected model interface:
    - input:  (batch, seq_len, num_assets)
    - output: (batch, num_assets) raw logits
    """
    model = build_portfolio_transformer(
        input_dim=num_assets,
        output_dim=num_assets,
        seq_len=config["seq_len"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    return model


# ----------------------------
# Loss / metrics
# ----------------------------
def portfolio_returns_from_logits(logits: torch.Tensor, future_returns: torch.Tensor):
    """
    logits:         (B, N)
    future_returns:  (B, N)
    returns:
        portfolio_returns: (B,)
        weights: (B, N)
    """
    weights = torch.softmax(logits, dim=-1)
    portfolio_returns = (weights * future_returns).sum(dim=-1)
    return portfolio_returns, weights


def sharpe_loss(portfolio_returns: torch.Tensor,weights: torch.Tensor, eps: float = 1e-8):
    """
    Negative Sharpe ratio:
    Sharpe = mean / std
    Loss   = -Sharpe
    """
    mean_ret = portfolio_returns.mean()
    std_ret = portfolio_returns.std(unbiased=False).clamp_min(eps)
    sharpe = (mean_ret / std_ret)

    penalty_weight = 1.0
    concentration_penalty = (weights ** 2).sum(dim=-1).mean()

    return -(sharpe) + (penalty_weight * concentration_penalty)


# ----------------------------
# Train / eval loop
# ----------------------------
def run_epoch(model, loader, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)

    batch_losses = []
    all_portfolio_returns = []

    for batch in loader:
         # (B, seq_len, N)
        encoder_input = batch["encoder_input"].to(device)
        future_returns = batch["label"].to(device)         # (B, N)

        with torch.set_grad_enabled(is_train):
            outputs = model(encoder_input)

            # Be a little flexible in case model returns tuple/dict
            if isinstance(outputs, dict):
                logits = outputs["logits"]
            elif isinstance(outputs, (tuple, list)):
                logits = outputs[0]
            else:
                logits = outputs

            if logits.shape != future_returns.shape:
                raise ValueError(
                    f"Shape mismatch: model output {tuple(logits.shape)} vs label {tuple(future_returns.shape)}. "
                    "Model must output (batch, num_assets)."
                )

            portfolio_rets, weights = portfolio_returns_from_logits(logits, future_returns)
            loss = sharpe_loss(portfolio_rets, weights)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        batch_losses.append(loss.detach().cpu())
        all_portfolio_returns.append(portfolio_rets.detach().cpu())

    all_portfolio_returns = torch.cat(all_portfolio_returns, dim=0)
    epoch_mean_return = all_portfolio_returns.mean().item()
    epoch_std_return = all_portfolio_returns.std(unbiased=False).clamp_min(1e-8).item()
    epoch_sharpe = epoch_mean_return / epoch_std_return
    avg_loss = torch.stack(batch_losses).mean().item()

    return avg_loss, epoch_mean_return, epoch_std_return, epoch_sharpe


# ----------------------------
# Main training function
# ----------------------------


@torch.no_grad()
def inspect_weights(model, loader, device):
    model.eval()
    batch = next(iter(loader))
    encoder_input = batch["encoder_input"].to(device)

    outputs = model(encoder_input)

    # Extract logits based on your model's return format
    if isinstance(outputs, dict):
        logits = outputs["logits"]
    elif isinstance(outputs, (tuple, list)):
        logits = outputs[0]
    else:
        logits = outputs
        
    # Convert logits to percentage weights
    weights = torch.softmax(logits, dim=-1)

    print("\n--- WEIGHT INSPECTION (Final Test Set) ---")
    print("Sample weights (First 5 days):")
    print(torch.round(weights[:5] * 100, decimals=1))

    print("\nMean allocation across this batch:")
    print(torch.round(weights.mean(dim=0) * 100, decimals=1))
    print("------------------------------------------\n")



def train_model(config: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    csv_path = config.get("csv_path", None)
    if not csv_path:
        raise ValueError(
            "Add 'csv_path' to config.py and point it to your merged multi-asset CSV."
        )

    Path(config["model_folder"]).mkdir(parents=True, exist_ok=True)
    Path(config["experiment_name"]).mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, scaler, num_assets = build_datasets(csv_path, config)

    # Update config dynamically from data
    config["num_assets"] = num_assets
    config["num_features"] = num_assets
    config["output_dim"] = num_assets

    train_loader = DataLoader(
        train_ds,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config["batch_size"],
        shuffle=False,
        drop_last=False,
    )

    model = get_model(config, num_assets).to(device)

    writer = SummaryWriter(log_dir=config["experiment_name"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
        eps=1e-8,
    )

    start_epoch = 0
    global_step = 0

    if config.get("preload"):
        ckpt_path = get_weights_file_path(config, config["preload"])
        print(f"Loading checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint.get("global_step", 0)

    best_val_sharpe = -float("inf")
    best_model_path = get_weights_file_path(config, "best")
    last_model_path = get_weights_file_path(config, "last")

    for epoch in range(start_epoch, config["num_epochs"]):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")

        train_loss, train_mean_ret, train_std_ret, train_sharpe = run_epoch(
            model, train_loader, device, optimizer=optimizer
        )
        val_loss, val_mean_ret, val_std_ret, val_sharpe = run_epoch(
            model, val_loader, device, optimizer=None
        )

        print(
            f"train_loss={train_loss:.6f} | train_return={train_mean_ret:.6f} | train_sharpe={train_sharpe:.4f}"
        )
        print(
            f"val_loss={val_loss:.6f} | val_return={val_mean_ret:.6f} | val_sharpe={val_sharpe:.4f}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("return/train", train_mean_ret, epoch)
        writer.add_scalar("return/val", val_mean_ret, epoch)
        writer.add_scalar("sharpe/train", train_sharpe, epoch)
        writer.add_scalar("sharpe/val", val_sharpe, epoch)
        writer.flush()

        # Save last checkpoint every epoch
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "num_assets": num_assets,
            },
            last_model_path,
        )

        # Save best model by validation Sharpe
        if val_sharpe > best_val_sharpe:
            best_val_sharpe = val_sharpe
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "num_assets": num_assets,
                },
                best_model_path,
            )
            print(f"Saved new best model to {best_model_path}")

        global_step += len(train_loader)

    # Final test evaluation using best model
    if Path(best_model_path).exists():
        print(f"\nLoading best checkpoint for test evaluation: {best_model_path}")
        best_ckpt = torch.load(best_model_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, test_mean_ret, test_std_ret, test_sharpe = run_epoch(
        model, test_loader, device, optimizer=None
    )

    print("\nFinal test results:")
    print(f"test_loss={test_loss:.6f}")
    print(f"test_return={test_mean_ret:.6f}")
    print(f"test_std={test_std_ret:.6f}")
    print(f"test_sharpe={test_sharpe:.4f}")


    baseline_mean, baseline_std, baseline_sharpe = evaluate_equal_weight(test_loader, device)

    print(f"baseline_return={baseline_mean:.6f}")
    print("\nEqual-weight baseline:")
    print(f"baseline_sharpe={baseline_sharpe:.4f}")
    print(f"baseline_std={baseline_std:.6f}")

    inspect_weights(model, test_loader, device)

    writer.close()
    return model

if __name__ == "__main__":
    cfg = get_config()

    # Add this to config.py if you have not already:
    # "csv_path": "data/your_merged_multi_asset_file.csv"
    train_model(cfg)