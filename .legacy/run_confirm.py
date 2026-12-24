"""Design check with the corrected EV reading (DELL-07), from the repository root: python .legacy/run_confirm.py [short]"""
import os
import sys

sys.path.insert(1, os.getcwd())  # controllers and tools

from confirm_20261224 import queue


if __name__ == "__main__":
    os.environ["PYTHONPATH"] = ".legacy"
    queue.main(len(sys.argv) > 1)
