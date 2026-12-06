"""Create a lean ZIP bundle of code and COIL-100 images for hosted notebooks."""

import argparse
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="coil100_cloud_bundle.zip")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = Path(args.output).resolve()
    dataset_root = root / "coil-100/coil-100"
    if not dataset_root.exists():
        dataset_root = root / "data/raw"
    roots = ["configs", "src", "scripts"]
    files = [root / "pyproject.toml", root / "requirements.txt", root / "README.md"]
    for entry in roots:
        files.extend(
            path
            for path in (root / entry).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    files = sorted({path for path in files if path.is_file()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_STORED, allowZip64=True) as archive:
        for path in files:
            archive.write(path, path.relative_to(root))
        for image in sorted(dataset_root.rglob("*.png")):
            archive.write(image, Path("coil-100/coil-100") / image.name)
    print(f"Created {output} ({output.stat().st_size / (1024**2):.1f} MiB, {len(files)} files)")


if __name__ == "__main__":
    main()
