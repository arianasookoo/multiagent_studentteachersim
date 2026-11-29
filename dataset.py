from pathlib import Path

import kagglehub

DATA_DIR = Path(__file__).resolve().parent / "data"

# Download latest version of the competition files into ./data
path = kagglehub.competition_download(
    "eedi-mining-misconceptions-in-mathematics",
    output_dir=str(DATA_DIR),
)

print("Path to competition files:", path)
