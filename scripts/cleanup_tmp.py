"""
Delete temporary artifacts created by evaluation/export helper scripts.

Safe to run repeatedly. Keeps final report artifacts and main model outputs.
"""

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import OUTPUTS_TMP_DIR


def rm_tree(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path)
        print(f"  removed {path}")


def main() -> None:
    print("Cleaning temporary artifacts...")
    rm_tree(OUTPUTS_TMP_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
