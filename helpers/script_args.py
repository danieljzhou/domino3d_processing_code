"""
Command-line handling shared by every stage script.

Implements the --dataset flag once so its behaviour is identical across all stage scripts.
"""
from __future__ import annotations

import sys


def apply_dataset_arg(config_module):
    """Extract --dataset (or --dataset=PATH) from sys.argv, load it into `config_module`, and strip it from argv; return the path or None."""
    args = sys.argv[1:]
    dataset = None
    keep = [sys.argv[0]]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--dataset":
            if i + 1 >= len(args):
                raise SystemExit("--dataset requires a path")
            dataset = args[i + 1]
            i += 2
        elif arg.startswith("--dataset="):
            dataset = arg.split("=", 1)[1]
            i += 1
        else:
            keep.append(arg)
            i += 1
    if dataset:
        config_module.set_dataset(dataset)
        sys.argv[:] = keep
    return dataset
