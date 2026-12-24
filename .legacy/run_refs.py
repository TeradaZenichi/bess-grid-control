"""Starts the references with the corrected EV reading from the repository root: python .legacy/run_refs.py"""
import os

from refs_20261224 import queue


if __name__ == "__main__":
    os.environ["PYTHONPATH"] = ".legacy"
    queue.main()
