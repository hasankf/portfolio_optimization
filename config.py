from pathlib import Path

def get_config():
    return {
        # Training
        "batch_size": 32,
        "num_epochs": 20,
        "lr": 1e-4,
        "weight_decay": 1e-5,    # Required by your new train.py

        # Data split (Time-based)
        "train_split": 0.8,      # Required by your new train.py
        "val_split": 0.1,        # Required by your new train.py
        
        # Data
        "csv_path": "data/merged_portfolio.csv", # Put your multi-asset CSV path here
        "seq_len": 30,           
        
        # NOTE: num_features and num_assets are automatically updated 
        # inside train.py based on how many columns are in your CSV!
        "num_features": 1,      
        "num_assets": 1,        

        # Model
        "d_model": 64,         
        "n_heads": 4,
        "num_layers": 2,
        "dropout": 0.3,

        # Output
        "output_dim": 1,        

        # Paths
        "model_folder": "weights",
        "model_basename": "finance_model_",
        "preload": None,
        "experiment_name": "runs/finance_model"
    }

def get_weights_file_path(config, epoch: str):
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)