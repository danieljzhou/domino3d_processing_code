"""
Command-line handling shared by every stage script.

Each stage script accepts a --dataset flag identifying which trial to
process; this module implements that flag once so the behaviour is
identical everywhere it appears.
"""
from __future__ import annotations

import sys


def apply_dataset_arg(config_module):
    """Extract --dataset from sys.argv, if present, and load it into `config_module`.

    Both `--dataset PATH` and `--dataset=PATH` are accepted. When found,
    the argument and its value are removed from sys.argv before returning,
    so that any argument parsing performed later by the calling script
    (for example click_scene_landmarks.py's positional frame-number
    argument) never sees it. When --dataset is absent, sys.argv is left
    untouched and config_module keeps whichever dataset it already had
    loaded, ordinarily the default set at import time.

    Returns the dataset path that was applied, or None if --dataset was
    not given.
    """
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
