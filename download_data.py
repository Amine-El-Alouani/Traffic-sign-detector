"""Download GTSRB into ./data/gtsrb (skipped if already there)."""
from common import ensure_data

if __name__ == "__main__":
    print("Dataset ready at:", ensure_data())