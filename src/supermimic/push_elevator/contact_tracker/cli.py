"""Train and evaluate the Go2 Unified Contact Tracker."""

import argparse

from . import ppo
from .playback import add_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    ppo.add_train_arguments(training)
    training.set_defaults(entry=ppo.train)
    add_arguments(sub)
    args = parser.parse_args()
    args.entry(args)


if __name__ == "__main__":
    main()
