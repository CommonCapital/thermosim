"""Run one experiment, as in the specification:

    python -m experiments.run configs/free_gas.yaml [--quick] [--out results]

Equivalent to ``thermosim run``.
"""

import sys

from thermosim.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", *sys.argv[1:]]))
