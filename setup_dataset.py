"""
setup_dataset.py
─────────────────
Guides the user through Kaggle API setup, downloads the
140k Real and Fake Faces dataset, and verifies the directory layout.

Usage:
    python setup_dataset.py

The script will:
1. Check for kaggle.json — if missing, walk you through creating it.
2. Download the dataset from Kaggle.
3. Verify that real/ and fake/ image folders are populated.
"""

import os
import sys
import json
import zipfile
import platform
from pathlib import Path

# ─── Banner ────────────────────────────────────────────────────────────────
BANNER = r"""
╔══════════════════════════════════════════════════════════════════╗
║        Deepfake Detector — Dataset Setup                         ║
║        Target: 140k Real and Fake Faces (Kaggle)                 ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ─── Expected Kaggle paths ──────────────────────────────────────────────────
if platform.system() == "Windows":
    KAGGLE_DIR  = Path(os.environ.get("USERPROFILE", "~")) / ".kaggle"
else:
    KAGGLE_DIR  = Path.home() / ".kaggle"

KAGGLE_JSON = KAGGLE_DIR / "kaggle.json"

DATASET_SLUG = "xhlulu/140k-real-and-fake-faces"
DATA_DIR = Path(__file__).parent / "data"
EXPECTED_DIRS = [
    DATA_DIR / "real_vs_fake" / "real-vs-fake" / "train" / "real",
    DATA_DIR / "real_vs_fake" / "real-vs-fake" / "train" / "fake",
    DATA_DIR / "real_vs_fake" / "real-vs-fake" / "test"  / "real",
    DATA_DIR / "real_vs_fake" / "real-vs-fake" / "test"  / "fake",
]


def step(n: int, text: str):
    print(f"\n{'─'*60}")
    print(f"  Step {n}: {text}")
    print(f"{'─'*60}")


def check_kaggle_json() -> bool:
    return KAGGLE_JSON.exists()


def guide_kaggle_setup():
    """Walk the user through creating kaggle.json interactively."""
    step(1, "Kaggle API Credentials Setup")
    print("""
  kaggle.json not found at:
      {path}

  To get your API token:
  ─────────────────────────────────────────────────────────────
  1. Go to  https://www.kaggle.com  and sign in (or create an account).
  2. Click your profile picture (top-right) → "Settings".
  3. Scroll to the "API" section → click  [Create New Token].
  4. A file called  kaggle.json  will download automatically.
  5. Move/copy it to:
         {path}
  ─────────────────────────────────────────────────────────────
    """.format(path=KAGGLE_JSON))

    # Interactive: let the user paste the JSON directly
    print("  ── Option A: Paste kaggle.json content here ──────────────────")
    print("  (Copy the entire contents of kaggle.json and paste below,")
    print("   then press Enter twice.  Or press Enter once to skip.)\n")

    lines = []
    try:
        while True:
            line = input()
            if line == "" and lines:
                break
            if line == "" and not lines:
                break
            lines.append(line)
    except EOFError:
        pass

    content = "\n".join(lines).strip()
    if content:
        try:
            data = json.loads(content)
            if "username" in data and "key" in data:
                KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
                with open(KAGGLE_JSON, "w") as f:
                    json.dump(data, f)
                # Restrict permissions on Unix
                if platform.system() != "Windows":
                    os.chmod(KAGGLE_JSON, 0o600)
                print(f"\n  ✅  kaggle.json saved to {KAGGLE_JSON}")
                return
            else:
                print("  ❌  JSON doesn't look like a kaggle.json (missing username/key).")
        except json.JSONDecodeError:
            print("  ❌  Could not parse JSON.")

    print("""
  ── Option B: Manual placement ────────────────────────────────
  Place kaggle.json at:
      {path}
  Then re-run this script.

  ── Option C: Environment variables ───────────────────────────
  Set KAGGLE_USERNAME and KAGGLE_KEY in your shell, e.g.:
      $env:KAGGLE_USERNAME="your_username"   (PowerShell)
      $env:KAGGLE_KEY="your_key"

  Then re-run this script.
    """.format(path=KAGGLE_JSON))
    sys.exit(1)


def download_dataset():
    step(2, "Downloading Dataset from Kaggle")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        import kaggle  # noqa — triggers auth check
    except ImportError:
        print("  kaggle package not found. Installing...")
        os.system(f"{sys.executable} -m pip install kaggle -q")
        import kaggle  # noqa

    print(f"  Downloading:  {DATASET_SLUG}")
    print(f"  Destination:  {DATA_DIR / 'real_vs_fake'}")
    print("  (This is ~3 GB — may take several minutes)\n")

    os.makedirs(DATA_DIR / "real_vs_fake", exist_ok=True)
    os.system(
        f'kaggle datasets download -d xhlulu/140k-real-and-fake-faces '
        f'--path "{DATA_DIR / "real_vs_fake"}" --unzip'
    )


def verify_dataset():
    step(3, "Verifying Dataset Layout")
    all_ok = True
    total_images = 0

    for d in EXPECTED_DIRS:
        if d.exists():
            count = len(list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.jpeg")))
            total_images += count
            status = "✅" if count > 0 else "⚠️ (empty!)"
            print(f"  {status}  {d.relative_to(DATA_DIR)}  [{count} images]")
            if count == 0:
                all_ok = False
        else:
            print(f"  ❌  MISSING: {d.relative_to(DATA_DIR)}")
            all_ok = False

    print(f"\n  Total images found: {total_images:,}")

    if all_ok and total_images > 100_000:
        print("\n  🎉  Dataset is ready! Run training with:")
        print("      python train.py")
    elif all_ok:
        print("\n  ⚠️  Dataset is smaller than expected. Check the download.")
    else:
        print("\n  ❌  Dataset layout is incorrect.")
        print("  Expected structure:")
        print("      data/real_vs_fake/real-vs-fake/train/real/")
        print("      data/real_vs_fake/real-vs-fake/train/fake/")
        print("      data/real_vs_fake/real-vs-fake/test/real/")
        print("      data/real_vs_fake/real-vs-fake/test/fake/")
        print("\n  If you downloaded manually, unzip and restructure accordingly.")
        sys.exit(1)


def main():
    print(BANNER)

    if not check_kaggle_json():
        # Check env vars too
        if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
            print("  ✅  Kaggle credentials found via environment variables.")
        else:
            guide_kaggle_setup()
    else:
        print(f"  ✅  kaggle.json found at {KAGGLE_JSON}")

    # Check if dataset already present
    already_downloaded = all(
        d.exists() and len(list(d.glob("*.*"))) > 100
        for d in EXPECTED_DIRS
    )

    if already_downloaded:
        print("\n  ℹ️  Dataset already appears to be downloaded.")
        choice = input("  Re-download? (y/N): ").strip().lower()
        if choice != "y":
            verify_dataset()
            return

    download_dataset()
    verify_dataset()


if __name__ == "__main__":
    main()
