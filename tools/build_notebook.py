"""CLI entrypoint sinh 2 notebook 3 lớp chuẩn của dự án (Local & Google Colab).

Cách chạy:
    python tools/build_notebook.py              # sinh cả 2 file trong notebooks/
    python tools/build_notebook.py --local-only # chỉ sinh GMM_EM_BankChurners.ipynb
    python tools/build_notebook.py --colab-only # chỉ sinh GMM_EM_BankChurnersColab.ipynb
"""

import argparse
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_step_notebooks import COLAB_NOTEBOOK, LOCAL_NOTEBOOK, NOTEBOOK_TARGETS, build


def main():
    parser = argparse.ArgumentParser(description="Sinh 2 notebook 3 lớp (Local & Colab) từ source src/.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local-only", action="store_true", help="Chỉ sinh notebooks/GMM_EM_BankChurners.ipynb")
    group.add_argument("--colab-only", action="store_true", help="Chỉ sinh notebooks/GMM_EM_BankChurnersColab.ipynb")
    args = parser.parse_args()

    if args.local_only:
        build(targets=(LOCAL_NOTEBOOK,))
    elif args.colab_only:
        build(targets=(COLAB_NOTEBOOK,))
    else:
        build(targets=NOTEBOOK_TARGETS)


if __name__ == "__main__":
    main()
