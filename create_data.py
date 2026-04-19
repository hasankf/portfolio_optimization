import yfinance as yf
import pandas as pd

print("STARTING SCRIPT")

tickers = ["AAPL", "MSFT", "NVDA", "TSLA"]

all_data = []

for ticker in tickers:
    print(f"Downloading {ticker}...")
    
    df = yf.Ticker(ticker).history(start="2015-01-01", end="2023-01-01")
    
    df = df[["Close"]]  # keep only close price
    df.rename(columns={"Close": ticker}, inplace=True)
    
    all_data.append(df)

# Merge all stocks into one dataframe
data = pd.concat(all_data, axis=1)

print("\nMerged Data Preview:")
print(data.head())

# Save to CSV
data.to_csv("data/merged_portfolio.csv")

print("\nSaved successfully to data/merged_portfolio.csv")