"""F10 iTransformer training and prediction entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from f10.cli import main

if __name__ == "__main__":
    main()
