"""COIL-100 downloader. The dataset is hosted by Columbia University."""

import argparse
import urllib.request
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip",
    )
    parser.add_argument("--archive", default="data/raw/coil-100.zip")
    args = parser.parse_args()
    archive = Path(args.archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        urllib.request.urlretrieve(args.url, archive)
    if not zipfile.is_zipfile(archive):
        raise RuntimeError("The configured source did not return a ZIP archive.")
    with zipfile.ZipFile(archive) as bundle:
        root = Path("data/raw").resolve()
        if any(
            not (root / item.filename).resolve().is_relative_to(root) for item in bundle.infolist()
        ):
            raise RuntimeError("Archive contains a path outside the extraction directory.")
        bundle.extractall("data/raw")
    print(f"Extracted dataset into data/raw from {archive}")


if __name__ == "__main__":
    main()
