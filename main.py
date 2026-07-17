"""
Industrial Safety Monitoring — Computer Vision

Default: launch the GUI dashboard.
CLI mode:  python main.py --cli --source video.mp4
"""

from __future__ import annotations

import argparse

import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Industrial safety monitoring with CV")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run OpenCV CLI instead of the GUI dashboard",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Webcam index (e.g. 0) or path to a video file (CLI mode)",
    )
    parser.add_argument(
        "--model",
        default=config.MODEL_NAME,
        help="Ultralytics YOLO model weights",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=config.CONFIDENCE,
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--device",
        default=config.DEVICE,
        help='Inference device: "cpu" or CUDA id like "0"',
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional path to save annotated video (CLI mode)",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV window (CLI mode)",
    )
    parser.add_argument("--no-helmet", action="store_true", help="Disable helmet requirement")
    parser.add_argument("--no-vest", action="store_true", help="Disable vest requirement")
    parser.add_argument("--no-zones", action="store_true", help="Disable restricted-zone checks")
    return parser.parse_args()


def run_cli(args: argparse.Namespace) -> None:
    from safety import SafetyPipeline
    from safety.detector import SafetyDetector

    if args.no_helmet:
        config.REQUIRE_HELMET = False
    if args.no_vest:
        config.REQUIRE_VEST = False
    if args.no_zones:
        config.CHECK_RESTRICTED_ZONES = False

    config.CONFIDENCE = args.conf
    config.DEVICE = args.device
    config.MODEL_NAME = args.model

    source: int | str = int(args.source) if str(args.source).isdigit() else args.source
    pipeline = SafetyPipeline(
        detector=SafetyDetector(model_name=args.model, conf=args.conf, device=args.device)
    )
    pipeline.run(source=source, display=not args.no_display, save_path=args.save)


def main() -> None:
    args = parse_args()
    if args.cli:
        run_cli(args)
    else:
        from dashboard import run_dashboard

        run_dashboard()


if __name__ == "__main__":
    main()
