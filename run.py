"""Run the historical SPY experiment from the repository root."""
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from src.data_preparation import load_sample
from src.neural_network import fit_models
from src.backtesting import evaluate


def main():
    output = Path("output")
    output.mkdir(exist_ok=True)
    data = load_sample("real_sample.zip", output)
    positions = fit_models(data, output)
    evaluate(data, positions, output)


if __name__ == "__main__":
    main()
