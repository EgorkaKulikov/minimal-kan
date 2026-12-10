#!/usr/bin/env python3
"""Forward the original Mini-KAN v23 command to the reproduction guide's script."""

import sys
from pathlib import Path


if __name__ == '__main__':
    scripts = Path(__file__).resolve().parents[1] / 'docs' / 'mini-kan-v23'
    sys.path.insert(0, str(scripts))
    from reproduce import main

    main()
