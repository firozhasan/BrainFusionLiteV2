import os
import subprocess
import sys
import zipfile
from pathlib import Path


def check_kaggle_json():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("ERROR: kaggle.json not found at", kaggle_json)
        print("To fix:")
        print("  1. Go to https://www.kaggle.com/settings -> API -> 'Create New Token'")
        print("  2. Move the downloaded kaggle.json to:", kaggle_json.parent)
        if sys.platform == "win32":
            print("  3. On Windows, also run: icacls %USERPROFILE%\\.kaggle\\kaggle.json /inheritance:r /grant:r \"%USERNAME%:R\"")
        else:
            print("  3. Run: chmod 600 ~/.kaggle/kaggle.json")
        sys.exit(1)
    print("kaggle.json found at", kaggle_json)


def install_kaggle():
    try:
        import kaggle  # noqa: F401
        print("kaggle package already installed.")
    except ImportError:
        print("Installing kaggle package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        print("kaggle installed successfully.")


def download_dataset(output_dir: str = "./brats2020"):
    dataset = "awsaf49/brats2020-training-data"
    zip_path = Path(output_dir) / "brats2020-training-data.zip"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading dataset '{dataset}' (~7 GB, may take a while)...")
    subprocess.check_call([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", dataset,
        "-p", str(output_path),
    ])
    print("Download complete.")
    return zip_path


def unzip_dataset(zip_path: Path, extract_to: str = "./brats2020"):
    extract_path = Path(extract_to)
    print(f"\nExtracting {zip_path} -> {extract_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        total = len(members)
        for i, member in enumerate(members, 1):
            zf.extract(member, extract_path)
            if i % 500 == 0 or i == total:
                print(f"  {i}/{total} files extracted", end="\r")
    print(f"\nExtraction complete. Files in: {extract_path.resolve()}")


def verify_structure(base_dir: str = "./brats2020"):
    expected = [
        "MICCAI_BraTS2020_TrainingData/name_mapping.csv",
        "MICCAI_BraTS2020_TrainingData/survival_info.csv",
    ]
    base = Path(base_dir)
    print("\nVerifying dataset structure...")
    all_ok = True
    for rel in expected:
        p = base / rel
        if p.exists():
            print(f"  [OK]  {rel}")
        else:
            print(f"  [MISSING] {rel}")
            all_ok = False

    # Count case folders
    training_dir = base / "MICCAI_BraTS2020_TrainingData"
    if training_dir.exists():
        cases = [d for d in training_dir.iterdir() if d.is_dir() and d.name.startswith("BraTS20")]
        print(f"  [OK]  {len(cases)} patient case folders found")
    else:
        print("  [MISSING] MICCAI_BraTS2020_TrainingData/ folder")
        all_ok = False

    if all_ok:
        print("\nDataset ready. Proceed to Step 2.")
    else:
        print("\nSome files are missing — check the download or re-run.")


def main():
    output_dir = "./brats2020"

    install_kaggle()
    check_kaggle_json()

    zip_path = download_dataset(output_dir)

    if zip_path.exists():
        unzip_dataset(zip_path, output_dir)
        zip_path.unlink()  # remove zip to save disk space
        print("Removed zip file to save space.")
    else:
        print(f"WARNING: Expected zip not found at {zip_path}. Skipping extraction.")

    verify_structure(output_dir)


if __name__ == "__main__":
    main()
