"""Download the WANDS dataset (~97 MB) from Wayfair's public GitHub repository into data/raw/."""
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
BASE = "https://github.com/wayfair/WANDS/raw/main/dataset/"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("product.csv", "query.csv", "label.csv"):
        dest = RAW / name
        if dest.exists():
            print(f"{name}: already present")
            continue
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(BASE + name, dest)
        print(f"  {dest.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
