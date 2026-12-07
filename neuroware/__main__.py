"""Allow ``python -m neuroware``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
