"""Download the UCI Incident Management event log and extract the CSV.

Only the Python standard library is used so the script also runs in
Azure Cloud Shell without installing anything.
"""

import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.logger import get_logger

logger = get_logger(__name__)

DEFAULT_URL = (
    "https://archive.ics.uci.edu/static/public/498/"
    "incident+management+process+enriched+event+log.zip"
)
DEFAULT_FILE_NAME = "incident_event_log.csv"


def download_dataset(url: str, output_dir: str, file_name: str = DEFAULT_FILE_NAME) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    target = output_path / file_name

    logger.info("Downloading %s", url)
    with urllib.request.urlopen(url, timeout=300) as response:
        payload = response.read()
    logger.info("Downloaded %.1f MB", len(payload) / 1_000_000)

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV file found in archive: {archive.namelist()}")
        with archive.open(csv_members[0]) as source, open(target, "wb") as destination:
            shutil.copyfileobj(source, destination)

    logger.info("Saved %s to %s", csv_members[0], target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw incident event log")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output_dir", default="artifacts/raw")
    parser.add_argument("--file_name", default=DEFAULT_FILE_NAME)
    args = parser.parse_args()
    download_dataset(args.url, args.output_dir, args.file_name)


if __name__ == "__main__":
    main()
