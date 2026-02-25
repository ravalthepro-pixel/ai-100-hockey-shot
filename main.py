import argparse
import torch

from src.preprocess import load_and_preprocess
from src.model import HockeyMLP
from src.train import train_model
from src.evaluate import evaluate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/raw_data.csv", help="Path to CSV dataset.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess(args.data, seed=args.seed)

    model = HockeyMLP(input_dim=X_train.shape[1])
    model = train_model(model, X_train, y_train, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)

    evaluate(model, X_test, y_test)

if __name__ == "__main__":
    main()
