import torch
from sklearn.preprocessing import StandardScaler

# Correct imports matching your actual project files
from config import get_config, get_weights_file_path
from train import get_model, load_market_frame 

def predict_tomorrow():
    # 1. Load config and set device
    config = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # 2. Load the data using your robust train.py function! (Fixes Issue #2)
    print("Loading data...")
    prices = load_market_frame(config["csv_path"])
    
    # Calculate returns just like in training
    returns_df = prices.pct_change().dropna()
    
    if len(returns_df) < config["seq_len"]:
        raise ValueError(f"Not enough data! Need at least {config['seq_len']} days.")

    # 3. Recreate the scaler dynamically using your config (Fixes Issue #1)
    train_end = int(len(returns_df) * config["train_split"])
    train_raw = returns_df.iloc[:train_end]
    
    scaler = StandardScaler()
    scaler.fit(train_raw.values)

    # 4. Grab the very last 30 days (seq_len) representing "Today"
    last_30_raw = returns_df.iloc[-config["seq_len"]:]
    last_30_scaled = scaler.transform(last_30_raw.values)

    # Convert to PyTorch tensor and add batch dimension: shape becomes (1, 30, 4)
    x_input = torch.tensor(last_30_scaled, dtype=torch.float32).unsqueeze(0).to(device)
    
    # 5. Build the model and load the trained weights
    num_assets = returns_df.shape[1]
    asset_names = returns_df.columns.tolist()
    
    # Initialize the architecture
    model = get_model(config, num_assets).to(device)

    # Load your best weights dynamically from config
    best_model_path = get_weights_file_path(config, "best")
    print(f"Loading trained brain from: {best_model_path}\n")
    
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval() # Set to evaluation mode (turns off dropout)

    # 6. Make the prediction!
    with torch.no_grad():
        outputs = model(x_input)
        
        # Handle dict/tuple/tensor output formats flexibly
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        elif isinstance(outputs, (tuple, list)):
            logits = outputs[0]
        else:
            logits = outputs

        # Convert raw logits to percentages that sum to 100%
        weights = torch.softmax(logits, dim=-1).squeeze(0)

    # 7. Print the final recommendation nicely
    print("========================================")
    print("   AI PORTFOLIO ALLOCATION FOR TOMORROW   ")
    print("========================================")
    
    for i, asset in enumerate(asset_names):
        pct = round(weights[i].item() * 100, 2)
        print(f"{asset}: {pct}%")
    print("========================================")

if __name__ == "__main__":
    predict_tomorrow()