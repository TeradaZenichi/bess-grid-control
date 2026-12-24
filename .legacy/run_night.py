"""Starts the last round of tests from the repository root: python .legacy/run_night.py [short]."""
import os
import sys

from night_20261223 import queue


if __name__ == "__main__":
    os.environ["PYTHONPATH"] = ".legacy"  # the runs find the night packages here and controllers in the root
    queue.main(len(sys.argv) > 1)
