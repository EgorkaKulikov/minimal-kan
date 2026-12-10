"""Run the experiment CLI directly from a source checkout."""

import sys
from pathlib import Path


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().with_name("src")))
    from minimal_kan_bench.cli import main

    sys.exit(main())
