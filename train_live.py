"""Watch training happen in the terminal, without touching the saved models.

    python train_live.py            # BiLSTM, a few seconds
    python train_live.py --muril    # MuRIL on the GPU, a few minutes

Run main.py once first (it prepares data/processed). Output goes to models/demo and results/demo.
"""
import argparse
import logging

from main import BILSTM, MURIL, ROOT, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--muril", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from src.data_loader import load_config

    config = load_config(ROOT / "config.yaml")
    if not (ROOT / config["paths"]["processed_dir"] / "train.csv").exists():
        raise SystemExit("No prepared data found. Run: python main.py")
    config["paths"].update(models_dir="models/demo", results_dir="results/demo")
    (ROOT / "results" / "demo").mkdir(parents=True, exist_ok=True)
    train_model(MURIL if args.muril else BILSTM, config, retrain=True)
    print("\nGraphs and reports are in results/demo/")


if __name__ == "__main__":
    main()
