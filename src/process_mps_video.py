"""Render a time-resolved Kerr observatory film from one MPS transfer map."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from src.mps_renderer import (
    MPSRenderer,
    ObservatoryConfig,
    RayStatus,
    RenderResult,
    resolve_device,
)
from src.torch_physics import TorchCamera


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Trace one Kerr transfer map on Apple MPS, then render a long-form "
            "hotspot and light-echo observatory video."
        )
    )
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="mps")
    parser.add_argument("--render-width", type=int, default=960)
    parser.add_argument("--render-height", type=int, default=540)
    parser.add_argument("--duration", type=float, default=24.0)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--time-start", type=float, default=0.0)
    parser.add_argument(
        "--time-span",
        type=float,
        default=120.0,
        help="Geometric observation-time span in GM/c^3.",
    )
    parser.add_argument("--spin", type=float, default=0.94)
    parser.add_argument("--inclination", type=float, default=78.0)
    parser.add_argument("--camera-radius", type=float, default=20.0)
    parser.add_argument("--fov", type=float, default=45.0)
    parser.add_argument("--disk-outer", type=float, default=20.0)
    parser.add_argument("--hotspot-radius", type=float)
    parser.add_argument("--hotspot-contrast", type=float, default=42.0)
    parser.add_argument("--hotspot-width", type=float, default=0.58)
    parser.add_argument("--hotspot-azimuth-width", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=10_000.0)
    parser.add_argument("--exposure", type=float, default=12.0)
    parser.add_argument("--step-size", type=float, default=0.7)
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/kerr_observatory_video.mp4")
    )
    parser.add_argument(
        "--cover", type=Path, default=Path("artifacts/kerr_observatory_video_cover.png")
    )
    parser.add_argument(
        "--beauty", type=Path, default=Path("artifacts/kerr_observatory_video_beauty.png")
    )
    parser.add_argument(
        "--transfer",
        type=Path,
        default=Path("artifacts/kerr_observatory_video_transfer.npz"),
    )
    parser.add_argument(
        "--reuse-transfer",
        action="store_true",
        help="Skip geodesic tracing and load --beauty plus --transfer from disk.",
    )
    return parser


def scientific_map(
    values: np.ndarray,
    mask: np.ndarray,
    minimum: float,
    maximum: float,
    color_map: int,
) -> np.ndarray:
    """Convert one scalar transfer layer to a masked OpenCV heat map."""
    scale = max(maximum - minimum, 1e-12)
    normalized = np.clip((np.nan_to_num(values, nan=minimum) - minimum) / scale, 0.0, 1.0)
    colored = cv2.applyColorMap((normalized * 255.0).astype(np.uint8), color_map)
    colored[~mask] = (3, 4, 8)
    return colored


def draw_light_curve(
    canvas: np.ndarray,
    flux: np.ndarray,
    current: int,
    times: np.ndarray,
    render_width: int,
    render_height: int,
) -> None:
    """Draw the complete observed light curve and highlight the current time."""
    scale = render_height / 540.0
    left, right = int(58 * scale), render_width - int(28 * scale)
    top, bottom = render_height + int(48 * scale), canvas.shape[0] - int(34 * scale)
    font_scale = max(0.48 * scale, 0.2)
    cv2.putText(
        canvas,
        "OBSERVED LIGHT CURVE  /  LENSING + DOPPLER BEAMING",
        (left, render_height + int(29 * scale)),
        cv2.FONT_HERSHEY_DUPLEX,
        font_scale,
        (170, 185, 205),
        1,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (left, bottom), (right, bottom), (62, 72, 88), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, top), (left, bottom), (62, 72, 88), 1, cv2.LINE_AA)

    low, high = float(flux.min()), float(flux.max())
    normalized = (flux - low) / max(high - low, 1e-12)
    xs = np.linspace(left, right, len(flux)).astype(np.int32)
    ys = (bottom - 6 - normalized * (bottom - top - 12)).astype(np.int32)
    points = np.stack((xs, ys), axis=1).reshape(-1, 1, 2)
    cv2.polylines(canvas, [points], False, (48, 66, 84), 1, cv2.LINE_AA)
    if current > 0:
        cv2.polylines(
            canvas, [points[: current + 1]], False, (90, 220, 255), 2, cv2.LINE_AA
        )
    x, y = int(xs[current]), int(ys[current])
    cv2.line(canvas, (x, top), (x, bottom), (65, 115, 155), 1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 5, (235, 245, 255), -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"t_obs = {times[current]:6.1f} GM/c^3",
        (right - int(205 * scale), render_height + int(29 * scale)),
        cv2.FONT_HERSHEY_DUPLEX,
        max(0.47 * scale, 0.2),
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )


def compose_frame(
    beauty_rgb: np.ndarray,
    redshift_panel: np.ndarray,
    delay_panel: np.ndarray,
    flux: np.ndarray,
    current: int,
    times: np.ndarray,
    spin: float,
    isco: float,
    higher_order_pixels: int,
) -> np.ndarray:
    """Compose the beauty render and scientific instruments into a 4:3 dashboard."""
    render_height, render_width = beauty_rgb.shape[:2]
    side_width = render_width // 3
    chart_height = render_height // 3
    canvas = np.full(
        (render_height + chart_height, render_width + side_width, 3),
        (6, 7, 12),
        dtype=np.uint8,
    )
    beauty_bgr = cv2.cvtColor(
        np.clip(beauty_rgb * 255.0, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR
    )
    canvas[:render_height, :render_width] = beauty_bgr
    cv2.rectangle(canvas, (0, 0), (render_width - 1, render_height - 1), (40, 45, 58), 1)

    scale = render_height / 540.0
    panel_left = render_width + int(12 * scale)
    panel_width = side_width - int(24 * scale)
    panel_height = int(panel_width * render_height / render_width)
    cv2.putText(
        canvas,
        "KERR OBSERVATORY",
        (panel_left, int(36 * scale)),
        cv2.FONT_HERSHEY_DUPLEX,
        max(0.66 * scale, 0.2),
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "TIME-RESOLVED PHOTON TRANSFER",
        (panel_left, int(60 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.39 * scale, 0.2),
        (120, 160, 190),
        1,
        cv2.LINE_AA,
    )

    first_y = int(98 * scale)
    cv2.putText(
        canvas,
        "FREQUENCY SHIFT  g",
        (panel_left, first_y - max(int(9 * scale), 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.43 * scale, 0.2),
        (178, 190, 210),
        1,
        cv2.LINE_AA,
    )
    canvas[first_y : first_y + panel_height, panel_left : panel_left + panel_width] = cv2.resize(
        redshift_panel, (panel_width, panel_height), interpolation=cv2.INTER_AREA
    )

    second_y = first_y + panel_height + int(52 * scale)
    cv2.putText(
        canvas,
        "LIGHT-TRAVEL DELAY  Delta t",
        (panel_left, second_y - max(int(9 * scale), 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.43 * scale, 0.2),
        (178, 190, 210),
        1,
        cv2.LINE_AA,
    )
    canvas[
        second_y : second_y + panel_height, panel_left : panel_left + panel_width
    ] = cv2.resize(delay_panel, (panel_width, panel_height), interpolation=cv2.INTER_AREA)

    info_y = second_y + panel_height + int(38 * scale)
    info = (
        f"a/M  {spin:.3f}",
        f"ISCO {isco:.3f} M",
        f"ORDER > 0  {higher_order_pixels:,} px",
        "APPLE METAL / MPS",
    )
    for line_index, line in enumerate(info):
        cv2.putText(
            canvas,
            line,
            (panel_left, info_y + line_index * max(int(25 * scale), 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.45 * scale, 0.2),
            (150, 180, 205) if line_index < 3 else (90, 220, 255),
            1,
            cv2.LINE_AA,
        )

    draw_light_curve(canvas, flux, current, times, render_width, render_height)
    return canvas


def main() -> None:
    args = build_parser().parse_args()
    if not (-1.0 < args.spin < 1.0):
        raise SystemExit("--spin must satisfy |a/M| < 1")
    if min(args.render_width, args.render_height, args.duration, args.fps) <= 0:
        raise SystemExit("Resolution, duration, and FPS must be positive")

    device = resolve_device(args.device)
    frame_count = int(round(args.duration * args.fps))
    times = np.linspace(
        args.time_start,
        args.time_start + args.time_span,
        frame_count,
        endpoint=False,
        dtype=np.float32,
    )
    camera = TorchCamera(
        radius=args.camera_radius,
        inclination=math.radians(args.inclination),
        fov=args.fov,
        resolution=(args.render_width, args.render_height),
    )
    config = ObservatoryConfig(
        spin=args.spin,
        disk_outer=args.disk_outer,
        disk_temperature=args.temperature,
        hotspot_radius=args.hotspot_radius,
        hotspot_width=args.hotspot_width,
        hotspot_azimuth_width=args.hotspot_azimuth_width,
        hotspot_contrast=args.hotspot_contrast,
        step_size=args.step_size,
        relative_tolerance=args.rtol,
        absolute_tolerance=args.atol,
        max_steps=args.max_steps,
        exposure=args.exposure,
    )
    renderer = MPSRenderer(camera, config, device)

    trace_started = time.perf_counter()
    if args.reuse_transfer:
        print(f"Loading cached transfer map from {args.transfer}...")
        base = RenderResult.load(args.beauty, args.transfer)
    else:
        print(
            f"Tracing one {args.render_width}x{args.render_height} transfer map on {device}..."
        )
        base = renderer.render(float(times[0]))
        args.beauty.parent.mkdir(parents=True, exist_ok=True)
        base.save(args.beauty, args.transfer)
    transfer = renderer.prepare_transfer(base)
    if device.type == "mps":
        torch.mps.synchronize()
    print(f"Transfer map ready in {time.perf_counter() - trace_started:.2f}s")

    print(f"Sampling {frame_count} points for the observed light curve...")
    flux = np.asarray(
        [renderer.observed_flux(transfer, float(observation_time)) for observation_time in times],
        dtype=np.float32,
    )

    disk = base.status == int(RayStatus.DISK)
    redshift_panel = scientific_map(base.redshift, disk, 0.2, 2.0, cv2.COLORMAP_MAGMA)
    finite_delay = base.delay[disk & np.isfinite(base.delay)]
    delay_low, delay_high = np.quantile(finite_delay, (0.02, 0.98))
    delay_panel = scientific_map(
        base.delay, disk, float(delay_low), float(delay_high), cv2.COLORMAP_VIRIDIS
    )
    higher_order_pixels = int(np.count_nonzero(base.image_order > 0))

    output_width = args.render_width + args.render_width // 3
    output_height = args.render_height + args.render_height // 3
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(args.output),
        (output_width, output_height),
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        fps=args.fps,
        quality=8,
        codec="libx264",
        ffmpeg_log_level="warning",
        output_params=["-preset", "medium", "-movflags", "+faststart"],
    )
    writer.send(None)

    encode_started = time.perf_counter()
    cover_written = False
    try:
        for frame_index, observation_time in enumerate(times):
            beauty = renderer.reshade(transfer, float(observation_time))
            frame = compose_frame(
                beauty,
                redshift_panel,
                delay_panel,
                flux,
                frame_index,
                times,
                args.spin,
                renderer.disk_inner,
                higher_order_pixels,
            )

            fade_frames = max(int(round(0.8 * args.fps)), 1)
            fade = min(
                1.0,
                frame_index / fade_frames,
                (frame_count - 1 - frame_index) / fade_frames,
            )
            fade = max(fade, 0.0)
            fade = fade * fade * (3.0 - 2.0 * fade)
            frame = np.clip(frame.astype(np.float32) * fade, 0.0, 255.0).astype(np.uint8)

            writer.send(frame)
            if not cover_written and frame_index == fade_frames:
                args.cover.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.cover), frame)
                cover_written = True
            if (frame_index + 1) % max(int(args.fps * 4), 1) == 0:
                print(f"Encoded {frame_index + 1}/{frame_count} frames")
    finally:
        writer.close()

    elapsed = time.perf_counter() - encode_started
    print(f"Video encoded in {elapsed:.2f}s: {args.output}")
    print(f"Duration: {frame_count / args.fps:.2f}s at {args.fps:g} fps")
    print(f"Cover: {args.cover}")
    print(f"Transfer layers: {args.transfer}")


if __name__ == "__main__":
    main()
