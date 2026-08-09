"""Command-line interfaces for BE-ToF training and evaluation."""

import argparse


DEPTH_OFFSETS = (0, 10000, 20000, 30000)


def _create_parser(description):
    return argparse.ArgumentParser(description=description)


def _add_runtime_arguments(parser, *, default_batch_size):
    runtime = parser.add_argument_group("runtime")
    runtime.add_argument(
        "--batch_size", type=int, default=default_batch_size, help="batch size"
    )
    runtime.add_argument("--gpu", type=int, default=0, help="visible CUDA device index")
    runtime.add_argument(
        "--depth_min",
        type=int,
        default=0,
        choices=DEPTH_OFFSETS,
        help="depth-range offset",
    )
    runtime.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional random seed",
    )


def _add_data_and_model_paths(parser):
    paths = parser.add_argument_group("paths")
    paths.add_argument(
        "--dataset_dir", type=str, default="dataset", help="dataset root directory"
    )
    paths.add_argument(
        "--model_dir",
        type=str,
        default="checkpoints/betof_0_3m.pth",
        help="checkpoint path",
    )
    return paths


def parse_train_args(argv=None):
    """Parse training-only command-line arguments."""
    parser = _create_parser("Train BE-ToF")
    _add_runtime_arguments(parser, default_batch_size=20)

    training = parser.add_argument_group("training")
    training.add_argument("--epoch", type=int, default=200, help="training epochs")
    training.add_argument(
        "--learning_rate", type=float, default=0.01, help="initial learning rate"
    )

    paths = _add_data_and_model_paths(parser)
    paths.add_argument(
        "--load_model",
        action="store_true",
        help="initialize model parameters from a checkpoint",
    )
    paths.add_argument(
        "--result_dir", type=str, default="result", help="output directory"
    )
    return parser.parse_args(argv)


def parse_test_args(argv=None):
    """Parse evaluation-only command-line arguments."""
    parser = _create_parser("Evaluate BE-ToF")
    _add_runtime_arguments(parser, default_batch_size=1)

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument(
        "--noise_level",
        type=str,
        default="high",
        choices=("high", "medium", "low"),
        help="simulated signal-to-noise ratio",
    )

    _add_data_and_model_paths(parser)
    return parser.parse_args(argv)
 
