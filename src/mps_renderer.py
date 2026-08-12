"""Time-resolved Kerr observatory rendered with Torch on Apple MPS."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
import torch

from src.torch_physics import (
    TorchCamera,
    generate_zamo_rays,
    hamiltonian,
    kerr_isco,
    kerr_metric_covariant,
    rk45_step,
)


Tensor = torch.Tensor


class RayStatus(IntEnum):
    ACTIVE = 0
    HORIZON = 1
    SKY = 2
    DISK = 3
    EXHAUSTED = 4
    INVALID = 5


@dataclass(frozen=True)
class ObservatoryConfig:
    """Physical and numerical controls for one observatory render."""

    mass: float = 1.0
    spin: float = 0.94
    disk_outer: float = 20.0
    disk_temperature: float = 10_000.0
    hotspot_radius: float | None = None
    hotspot_width: float = 0.65
    hotspot_azimuth_width: float = 0.16
    hotspot_contrast: float = 12.0
    hotspot_phase: float = 0.0
    step_size: float = 0.7
    relative_tolerance: float = 2e-5
    absolute_tolerance: float = 1e-6
    minimum_step: float = 1e-4
    max_steps: int = 900
    escape_radius: float | None = None
    exposure: float = 16.0


@dataclass(frozen=True)
class RenderResult:
    """Beauty image plus per-pixel scientific observables."""

    rgb: np.ndarray
    status: np.ndarray
    redshift: np.ndarray
    delay: np.ndarray
    emission_radius: np.ndarray
    emission_azimuth: np.ndarray
    image_order: np.ndarray
    constraint_error: np.ndarray
    metadata: dict[str, float | int | str]

    @classmethod
    def load(cls, image_path: str | Path, layers_path: str | Path) -> "RenderResult":
        """Load a saved beauty image and transfer layers for cached re-shading."""
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        with np.load(layers_path) as layers:
            metadata_keys = (
                "device",
                "mass",
                "spin",
                "isco",
                "observation_time",
                "initial_constraint_max",
                "completed_steps",
                "rejected_attempts",
                "escape_radius",
            )
            metadata = {
                key: layers[key].item() for key in metadata_keys if key in layers.files
            }
            return cls(
                rgb=image,
                status=layers["status"],
                redshift=layers["redshift"],
                delay=layers["delay"],
                emission_radius=layers["emission_radius"],
                emission_azimuth=layers["emission_azimuth"],
                image_order=layers["image_order"],
                constraint_error=layers["constraint_error"],
                metadata=metadata,
            )

    def save(self, image_path: str | Path, layers_path: str | Path | None = None) -> None:
        image_path = Path(image_path)
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = np.clip(self.rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(image, mode="RGB").save(image_path)

        if layers_path is not None:
            layers_path = Path(layers_path)
            layers_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                layers_path,
                status=self.status,
                redshift=self.redshift,
                delay=self.delay,
                emission_radius=self.emission_radius,
                emission_azimuth=self.emission_azimuth,
                image_order=self.image_order,
                constraint_error=self.constraint_error,
                **self.metadata,
            )

    def save_diagnostics(self, path: str | Path) -> None:
        """Save a compact observatory dashboard for the scientific layers."""
        import matplotlib.pyplot as plt

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        panels = (
            (self.rgb, "Beauty render", None, None, None),
            (self.redshift, "Frequency shift g", "magma", 0.2, 2.0),
            (self.delay, "Travel delay [M]", "viridis", None, None),
            (self.emission_radius, "Emission radius [M]", "plasma", None, None),
            (self.image_order, "Image order", "cividis", 0, None),
            (
                np.log10(np.maximum(self.constraint_error, 1e-12)),
                "log10 |Hamiltonian|",
                "turbo",
                -8,
                -2,
            ),
        )
        for axis, (data, title, cmap, vmin, vmax) in zip(axes.flat, panels):
            artist = axis.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
            axis.set_title(title)
            axis.axis("off")
            if data.ndim == 2:
                figure.colorbar(artist, ax=axis, fraction=0.045, pad=0.02)
        figure.suptitle(
            f"Kerr observatory — a/M={self.metadata['spin']}, "
            f"ISCO={self.metadata['isco']:.3f}M"
        )
        figure.savefig(path, dpi=140)
        plt.close(figure)


@dataclass(frozen=True)
class PreparedTransfer:
    """A traced stationary Kerr scene held on one Torch device for re-shading."""

    background: Tensor
    disk_indices: Tensor
    radius: Tensor
    azimuth: Tensor
    redshift: Tensor
    delay: Tensor
    image_order: Tensor
    resolution: tuple[int, int]
    background_flux: Tensor


def resolve_device(requested: str = "mps") -> torch.device:
    """Resolve a requested Torch device without silently faking MPS."""
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "Apple MPS is unavailable. Run on an Apple-silicon Mac with an "
            "MPS-enabled PyTorch build, or explicitly pass --device cpu."
        )
    return torch.device(requested)


def orbital_frequency(radius: Tensor | float, M: float, a: float) -> Tensor | float:
    """Prograde equatorial circular-orbit angular frequency dphi/dt."""
    return math.sqrt(M) / (radius ** 1.5 + a * math.sqrt(M))


class MPSRenderer:
    """Batched backward Kerr ray tracer for MPS and Torch CPU."""

    def __init__(
        self,
        camera: TorchCamera,
        config: ObservatoryConfig,
        device: torch.device | str = "mps",
    ) -> None:
        self.camera = camera
        self.config = config
        self.device = torch.device(device)
        self.dtype = torch.float32

        if not (abs(config.spin) < config.mass):
            raise ValueError("Kerr spin must satisfy |spin| < mass")
        if camera.radius <= 2.0 * config.mass:
            raise ValueError("Camera radius must be greater than 2M")
        self.disk_inner = kerr_isco(config.mass, config.spin)
        if config.disk_outer <= self.disk_inner:
            raise ValueError("disk_outer must be outside the ISCO")

    @torch.no_grad()
    def render(
        self,
        observation_time: float = 0.0,
        progress: Callable[[int, int, int], None] | None = None,
    ) -> RenderResult:
        """Trace rays and return both a beauty image and scientific layers."""
        cfg = self.config
        M, a = cfg.mass, cfg.spin
        width, height = self.camera.resolution
        count = width * height

        state = generate_zamo_rays(self.camera, M, a, self.device, self.dtype)
        initial_constraint = hamiltonian(state, M, a).abs()
        active = torch.ones(count, dtype=torch.bool, device=self.device)
        status = torch.full(
            (count,), int(RayStatus.ACTIVE), dtype=torch.int32, device=self.device
        )
        equator_crossings = torch.zeros(count, dtype=torch.int32, device=self.device)
        image_order = torch.zeros(count, dtype=torch.int32, device=self.device)
        terminal_state = state.clone()
        step_sizes = torch.full(
            (count,), cfg.step_size, dtype=self.dtype, device=self.device
        )
        rejected_attempts = torch.zeros((), dtype=torch.int64, device=self.device)

        nan = float("nan")
        redshift = torch.full((count,), nan, device=self.device, dtype=self.dtype)
        delay = torch.full((count,), nan, device=self.device, dtype=self.dtype)
        emission_radius = torch.full((count,), nan, device=self.device, dtype=self.dtype)
        emission_azimuth = torch.full((count,), nan, device=self.device, dtype=self.dtype)
        constraint_error = torch.full((count,), nan, device=self.device, dtype=self.dtype)

        r_plus = M + math.sqrt(M * M - a * a)
        capture_radius = 1.05 * r_plus
        escape_radius = cfg.escape_radius or max(2.5 * self.camera.radius, 50.0 * M)
        half_pi = math.pi / 2.0
        completed_steps = 0

        for step_index in range(cfg.max_steps):
            indices = torch.nonzero(active, as_tuple=False).flatten()
            if indices.numel() == 0:
                break

            old_state = state.index_select(0, indices)
            radial_clearance = (old_state[:, 1] - capture_radius) / (4.0 * M)
            radial_limit = cfg.step_size * radial_clearance.clamp(0.03, 1.0)
            step = torch.minimum(step_sizes.index_select(0, indices), radial_limit)
            candidate_state, local_error = rk45_step(old_state, step, M, a)
            completed_steps = step_index + 1

            finite = torch.isfinite(candidate_state).all(dim=1) & torch.isfinite(
                local_error
            ).all(dim=1)
            scale = cfg.absolute_tolerance + cfg.relative_tolerance * torch.maximum(
                old_state.abs(), candidate_state.abs()
            )
            error_norm = torch.sqrt(torch.mean((local_error / scale).square(), dim=1))
            accepted = finite & (error_norm <= 1.0)
            rejected_attempts += (~accepted).sum()

            safe_error = torch.where(finite, error_norm, torch.full_like(error_norm, 1e6))
            factor = (0.9 * safe_error.clamp_min(1e-8).pow(-0.2)).clamp(0.2, 3.0)
            proposed_step = (step * factor).clamp(cfg.minimum_step, cfg.step_size)
            step_sizes.index_copy_(0, indices, proposed_step)

            stalled = (~accepted) & (step <= 1.01 * cfg.minimum_step)
            near_horizon = stalled & (old_state[:, 1] < 1.2 * capture_radius)
            invalid = stalled & ~near_horizon
            self._finish(
                indices,
                old_state,
                near_horizon,
                RayStatus.HORIZON,
                active,
                status,
                terminal_state,
            )
            self._finish(
                indices,
                old_state,
                invalid,
                RayStatus.INVALID,
                active,
                status,
                terminal_state,
            )

            accepted_local = torch.nonzero(accepted, as_tuple=False).flatten()
            if accepted_local.numel() == 0:
                continue
            accepted_indices = indices.index_select(0, accepted_local)
            accepted_old = old_state.index_select(0, accepted_local)
            accepted_step = step.index_select(0, accepted_local)
            next_state = candidate_state.index_select(0, accepted_local)
            next_state = self._normalize_polar_coordinates(next_state)
            state.index_copy_(0, accepted_indices, next_state)

            denominator = next_state[:, 2] - accepted_old[:, 2]
            crossed = (
                ((accepted_old[:, 2] - half_pi) * (next_state[:, 2] - half_pi) <= 0.0)
                & (denominator.abs() > 1e-10)
            )

            crossing_local = torch.nonzero(crossed, as_tuple=False).flatten()
            if crossing_local.numel() > 0:
                crossing_global = accepted_indices.index_select(0, crossing_local)
                crossing_old = accepted_old.index_select(0, crossing_local)
                crossing_next = next_state.index_select(0, crossing_local)
                fraction = (
                    (half_pi - crossing_old[:, 2])
                    / (crossing_next[:, 2] - crossing_old[:, 2])
                ).clamp(0.0, 1.0)
                crossing_step = accepted_step.index_select(0, crossing_local) * fraction
                crossing_state, _ = rk45_step(crossing_old, crossing_step, M, a)
                crossing_state = self._normalize_polar_coordinates(crossing_state)
                crossing_radius = crossing_state[:, 1]
                disk_hit = (
                    (crossing_radius >= self.disk_inner)
                    & (crossing_radius <= cfg.disk_outer)
                )

                disk_local = torch.nonzero(disk_hit, as_tuple=False).flatten()
                if disk_local.numel() > 0:
                    disk_global = crossing_global.index_select(0, disk_local)
                    disk_state = crossing_state.index_select(0, disk_local)
                    terminal_state.index_copy_(0, disk_global, disk_state)
                    status[disk_global] = int(RayStatus.DISK)
                    active[disk_global] = False
                    image_order[disk_global] = equator_crossings[disk_global]
                    emission_radius[disk_global] = disk_state[:, 1]
                    emission_azimuth[disk_global] = disk_state[:, 3]
                    delay[disk_global] = -disk_state[:, 0]

                equator_crossings.index_add_(
                    0,
                    crossing_global,
                    torch.ones_like(crossing_global, dtype=torch.int32),
                )

            still_active = active.index_select(0, accepted_indices)
            horizon = still_active & (next_state[:, 1] <= capture_radius)
            escaped = still_active & (next_state[:, 1] >= escape_radius)

            self._finish(
                accepted_indices,
                next_state,
                horizon,
                RayStatus.HORIZON,
                active,
                status,
                terminal_state,
            )
            self._finish(
                accepted_indices,
                next_state,
                escaped,
                RayStatus.SKY,
                active,
                status,
                terminal_state,
            )

            if progress is not None and (step_index + 1) % 50 == 0:
                remaining = int(active.sum().detach().cpu())
                progress(step_index + 1, cfg.max_steps, remaining)

        exhausted = torch.nonzero(active, as_tuple=False).flatten()
        if exhausted.numel() > 0:
            status[exhausted] = int(RayStatus.EXHAUSTED)
            terminal_state.index_copy_(0, exhausted, state.index_select(0, exhausted))

        valid_terminal = (status == int(RayStatus.SKY)) | (status == int(RayStatus.DISK))
        valid_indices = torch.nonzero(valid_terminal, as_tuple=False).flatten()
        if valid_indices.numel() > 0:
            errors = hamiltonian(terminal_state.index_select(0, valid_indices), M, a).abs()
            constraint_error[valid_indices] = errors

        disk_mask = status == int(RayStatus.DISK)
        disk_indices = torch.nonzero(disk_mask, as_tuple=False).flatten()
        if disk_indices.numel() > 0:
            disk_states = terminal_state.index_select(0, disk_indices)
            g_factor = self._redshift_factor(disk_states)
            redshift[disk_indices] = g_factor

        rgb = self._shade(
            terminal_state,
            status,
            redshift,
            delay,
            image_order,
            observation_time,
        )

        def image(array: Tensor) -> np.ndarray:
            return array.reshape(height, width).detach().cpu().numpy()

        return RenderResult(
            rgb=rgb.reshape(height, width, 3).detach().cpu().numpy(),
            status=image(status).astype(np.uint8),
            redshift=image(redshift),
            delay=image(delay),
            emission_radius=image(emission_radius),
            emission_azimuth=image(emission_azimuth),
            image_order=image(image_order).astype(np.int16),
            constraint_error=image(constraint_error),
            metadata={
                "device": str(self.device),
                "mass": M,
                "spin": a,
                "isco": self.disk_inner,
                "observation_time": observation_time,
                "initial_constraint_max": float(initial_constraint.max().detach().cpu()),
                "completed_steps": completed_steps,
                "rejected_attempts": int(rejected_attempts.detach().cpu()),
                "escape_radius": escape_radius,
            },
        )

    @torch.no_grad()
    def prepare_transfer(self, result: RenderResult) -> PreparedTransfer:
        """Upload a completed trace once so many times can be shaded cheaply."""
        width, height = self.camera.resolution
        if result.status.shape != (height, width):
            raise ValueError("RenderResult resolution does not match this renderer")

        status = torch.as_tensor(result.status.reshape(-1), device=self.device)
        disk_indices = torch.nonzero(
            status == int(RayStatus.DISK), as_tuple=False
        ).flatten()
        background = torch.as_tensor(
            result.rgb.reshape(-1, 3), device=self.device, dtype=self.dtype
        ).clone()
        background[disk_indices] = 0.0

        def disk_values(array: np.ndarray, dtype: torch.dtype = torch.float32) -> Tensor:
            values = torch.as_tensor(array.reshape(-1), device=self.device, dtype=dtype)
            return values.index_select(0, disk_indices)

        return PreparedTransfer(
            background=background,
            disk_indices=disk_indices,
            radius=disk_values(result.emission_radius),
            azimuth=disk_values(result.emission_azimuth),
            redshift=disk_values(result.redshift),
            delay=disk_values(result.delay),
            image_order=disk_values(result.image_order, torch.int32),
            resolution=(width, height),
            background_flux=background.sum(),
        )

    @torch.no_grad()
    def reshade(self, transfer: PreparedTransfer, observation_time: float) -> np.ndarray:
        """Re-shade one observation time without integrating another geodesic."""
        rgb = transfer.background.clone()
        rgb[transfer.disk_indices] = self._shade_disk(
            transfer.radius,
            transfer.azimuth,
            transfer.redshift,
            transfer.delay,
            transfer.image_order,
            observation_time,
        )
        width, height = transfer.resolution
        return rgb.reshape(height, width, 3).detach().cpu().numpy()

    @torch.no_grad()
    def observed_flux(self, transfer: PreparedTransfer, observation_time: float) -> float:
        """Return mean image brightness for a cached observation time."""
        disk_rgb = self._shade_disk(
            transfer.radius,
            transfer.azimuth,
            transfer.redshift,
            transfer.delay,
            transfer.image_order,
            observation_time,
        )
        width, height = transfer.resolution
        total = transfer.background_flux + disk_rgb.sum()
        return float((total / (width * height * 3)).detach().cpu())

    @staticmethod
    def _finish(
        active_indices: Tensor,
        next_state: Tensor,
        local_mask: Tensor,
        ray_status: RayStatus,
        active: Tensor,
        status: Tensor,
        terminal_state: Tensor,
    ) -> None:
        local = torch.nonzero(local_mask, as_tuple=False).flatten()
        if local.numel() == 0:
            return
        global_indices = active_indices.index_select(0, local)
        terminal_state.index_copy_(0, global_indices, next_state.index_select(0, local))
        status[global_indices] = int(ray_status)
        active[global_indices] = False

    @staticmethod
    def _normalize_polar_coordinates(state: Tensor) -> Tensor:
        """Reflect Boyer-Lindquist coordinates cleanly across either pole."""
        theta = torch.remainder(state[:, 2], 2.0 * math.pi)
        reflected = theta > math.pi
        normalized_theta = torch.where(reflected, 2.0 * math.pi - theta, theta)
        result = state.clone()
        result[:, 2] = normalized_theta
        result[:, 3] = state[:, 3] + reflected.to(state.dtype) * math.pi
        result[:, 6] = torch.where(reflected, -state[:, 6], state[:, 6])
        return result

    def _redshift_factor(self, disk_state: Tensor) -> Tensor:
        """Invariant observed/emitted frequency ratio for a Keplerian emitter."""
        M, a = self.config.mass, self.config.spin
        radius = disk_state[:, 1]
        theta = torch.full_like(radius, math.pi / 2.0)
        p_t, p_phi = disk_state[:, 4], disk_state[:, 7]
        g_tt, g_tphi, _, _, g_phiphi = kerr_metric_covariant(radius, theta, M, a)
        omega = orbital_frequency(radius, M, a)
        u_t = (-(g_tt + 2.0 * omega * g_tphi + omega.square() * g_phiphi)).rsqrt()

        # Rays are past-directed; reversing them gives the physical photon.
        emitted_energy = u_t * (p_t + omega * p_phi)
        return emitted_energy.reciprocal().clamp(0.03, 12.0)

    def _shade(
        self,
        state: Tensor,
        status: Tensor,
        redshift: Tensor,
        delay: Tensor,
        image_order: Tensor,
        observation_time: float,
    ) -> Tensor:
        rgb = torch.zeros((state.shape[0], 3), device=self.device, dtype=self.dtype)

        sky_indices = torch.nonzero(status == int(RayStatus.SKY), as_tuple=False).flatten()
        if sky_indices.numel() > 0:
            sky_state = state.index_select(0, sky_indices)
            rgb[sky_indices] = self._sample_sky(sky_state[:, 2], sky_state[:, 3])

        disk_indices = torch.nonzero(status == int(RayStatus.DISK), as_tuple=False).flatten()
        if disk_indices.numel() == 0:
            return rgb

        disk_state = state.index_select(0, disk_indices)
        radius = disk_state[:, 1]
        phi = disk_state[:, 3]
        g_factor = redshift.index_select(0, disk_indices)
        ray_delay = delay.index_select(0, disk_indices)
        order = image_order.index_select(0, disk_indices)

        rgb[disk_indices] = self._shade_disk(
            radius, phi, g_factor, ray_delay, order, observation_time
        )
        return rgb

    def _shade_disk(
        self,
        radius: Tensor,
        phi: Tensor,
        g_factor: Tensor,
        ray_delay: Tensor,
        order: Tensor,
        observation_time: float,
    ) -> Tensor:
        """Shade cached disk transfer samples at one observation time."""

        temperature = self._disk_temperature(radius)
        hotspot_radius = self.config.hotspot_radius
        if hotspot_radius is None:
            hotspot_radius = min(
                max(1.8 * self.disk_inner, self.disk_inner + 1.5 * self.config.mass),
                0.8 * self.config.disk_outer,
            )
        hotspot_omega = orbital_frequency(hotspot_radius, self.config.mass, self.config.spin)
        emission_time = observation_time - ray_delay
        hotspot_phi = self.config.hotspot_phase + hotspot_omega * emission_time
        angular_distance = torch.atan2(
            torch.sin(phi - hotspot_phi), torch.cos(phi - hotspot_phi)
        )
        hotspot = torch.exp(
            -0.5 * ((radius - hotspot_radius) / self.config.hotspot_width).square()
            -0.5 * (angular_distance / self.config.hotspot_azimuth_width).square()
        )

        spiral = 0.88 + 0.12 * torch.sin(
            5.0 * phi - 2.5 * torch.log(radius / self.disk_inner)
        )
        emissivity = spiral * (1.0 + self.config.hotspot_contrast * hotspot)
        emissivity = emissivity / (1.0 + 0.12 * order.to(self.dtype))

        # Three spectral samples. I_nu / nu^3 is invariant, so the g^3
        # transfer cancels the shifted nu^3 Planck prefactor; g remains in
        # the exponential through the emitted frequency nu_obs / g.
        wavelengths = torch.tensor(
            (650e-9, 550e-9, 450e-9), device=self.device, dtype=self.dtype
        )
        frequencies = 299_792_458.0 / wavelengths
        reference = frequencies[1]
        exponent = (
            6.626_070_15e-34
            * frequencies[None, :]
            / (
                1.380_649e-23
                * temperature[:, None]
                * g_factor[:, None]
            )
        ).clamp(1e-4, 80.0)
        spectrum = (frequencies / reference).pow(3)[None, :] / torch.expm1(exponent)
        linear_rgb = spectrum * emissivity[:, None]
        mapped = 1.0 - torch.exp(-self.config.exposure * linear_rgb)
        return mapped.clamp(0.0, 1.0)

    def _disk_temperature(self, radius: Tensor) -> Tensor:
        """Zero-torque thin-disk temperature profile normalized at its peak."""
        ratio = radius / self.disk_inner
        profile = ratio.pow(-0.75) * (1.0 - ratio.rsqrt()).clamp_min(0.0).pow(0.25)
        peak_ratio = 49.0 / 36.0
        peak = peak_ratio ** -0.75 * (1.0 - peak_ratio ** -0.5) ** 0.25
        return (self.config.disk_temperature * profile / peak).clamp_min(100.0)

    def _sample_sky(self, theta: Tensor, phi: Tensor) -> Tensor:
        """Deterministic star field with a faint galactic band."""
        u = torch.remainder(phi, 2.0 * math.pi) / (2.0 * math.pi)
        v = torch.remainder(theta, math.pi) / math.pi
        hashed = torch.frac(torch.sin(u * 12_989.8 + v * 78_233.0) * 43_758.5453)
        stars = ((hashed > 0.9975).to(self.dtype) * hashed.pow(20.0))[:, None]
        star_color = torch.tensor((0.85, 0.91, 1.0), device=self.device, dtype=self.dtype)

        band_center = 0.5 + 0.08 * torch.sin(2.0 * math.pi * u)
        band = torch.exp(-((v - band_center) / 0.075).square())[:, None]
        band_color = torch.tensor((0.025, 0.012, 0.04), device=self.device, dtype=self.dtype)
        background = torch.tensor((0.001, 0.002, 0.006), device=self.device, dtype=self.dtype)
        return (background + band * band_color + stars * star_color).clamp(0.0, 1.0)
