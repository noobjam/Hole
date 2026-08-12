"""Command-line entry point for the Apple MPS Kerr observatory."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from src.mps_renderer import MPSRenderer, ObservatoryConfig, RayStatus, resolve_device
from src.torch_physics import TorchCamera


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render a time-resolved Kerr accretion disk and orbiting hotspot "
            "with PyTorch on Apple Metal."
        )
    )
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="mps")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--camera-radius", type=float, default=20.0)
    parser.add_argument(
        "--inclination",
        type=float,
        default=78.0,
        help="Camera polar angle from the spin axis, in degrees.",
    )
    parser.add_argument("--azimuth", type=float, default=0.0, help="Camera azimuth in degrees.")
    parser.add_argument("--fov", type=float, default=45.0)
    parser.add_argument(
        "--spin",
        type=float,
        default=0.94,
        help="Dimensionless Kerr spin a/M; must satisfy |a/M| < 1.",
    )
    parser.add_argument("--disk-outer", type=float, default=20.0)
    parser.add_argument("--temperature", type=float, default=10_000.0)
    parser.add_argument("--hotspot-radius", type=float)
    parser.add_argument("--hotspot-contrast", type=float, default=12.0)
    parser.add_argument(
        "--time",
        type=float,
        default=0.0,
        help="Observation time in geometric units GM/c^3.",
    )
    parser.add_argument(
        "--step-size", type=float, default=0.7, help="Maximum adaptive affine step."
    )
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--exposure", type=float, default=16.0)
    parser.add_argument("--output", type=Path, default=Path("kerr_observatory.png"))
    parser.add_argument(
        "--layers", type=Path, default=Path("kerr_observatory_layers.npz")
    )
    parser.add_argument(
        "--diagnostics", type=Path, default=Path("kerr_observatory_diagnostics.png")
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not (-1.0 < args.spin < 1.0):
        raise SystemExit("--spin must satisfy |a/M| < 1")
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be positive")

    device = resolve_device(args.device)
    camera = TorchCamera(
        radius=args.camera_radius,
        inclination=math.radians(args.inclination),
        azimuth=math.radians(args.azimuth),
        fov=args.fov,
        resolution=(args.width, args.height),
    )
    config = ObservatoryConfig(
        spin=args.spin,
        disk_outer=args.disk_outer,
        disk_temperature=args.temperature,
        hotspot_radius=args.hotspot_radius,
        hotspot_contrast=args.hotspot_contrast,
        step_size=args.step_size,
        relative_tolerance=args.rtol,
        absolute_tolerance=args.atol,
        max_steps=args.max_steps,
        exposure=args.exposure,
    )
    renderer = MPSRenderer(camera, config, device)

    print(
        f"Tracing {args.width}x{args.height} Kerr image on {device} "
        f"(a/M={args.spin:.3f}, ISCO={renderer.disk_inner:.3f}M)..."
    )
    started = time.perf_counter()
    result = renderer.render(observation_time=args.time)
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started

    result.save(args.output, args.layers)
    result.save_diagnostics(args.diagnostics)

    values, counts = np.unique(result.status, return_counts=True)
    labels = {int(item): item.name.lower() for item in RayStatus}
    summary = ", ".join(
        f"{labels.get(int(value), str(value))}={int(count)}"
        for value, count in zip(values, counts)
    )
    print(f"Finished in {elapsed:.2f}s: {summary}")
    print(f"Initial max |H|: {result.metadata['initial_constraint_max']:.3e}")
    print(f"Beauty: {args.output}")
    print(f"Diagnostics: {args.diagnostics}")
    print(f"Scientific layers: {args.layers}")


if __name__ == "__main__":
    main()
