"""Torch Kerr geodesics for CPU and Apple Metal (MPS).

The state layout matches the NumPy renderer:
``[t, r, theta, phi, p_t, p_r, p_theta, p_phi]`` in
Boyer-Lindquist coordinates with ``G = c = 1``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class TorchCamera:
    """Camera parameters used to construct a local ZAMO image plane."""

    radius: float = 20.0
    inclination: float = math.radians(78.0)
    azimuth: float = 0.0
    fov: float = 45.0
    resolution: tuple[int, int] = (640, 360)


def kerr_metric_covariant(r: Tensor, theta: Tensor, M: float, a: float) -> tuple[Tensor, ...]:
    """Return the five non-zero covariant Kerr metric components."""
    r2 = r.square()
    a2 = a * a
    sin2 = torch.sin(theta).square().clamp_min(1e-12)
    sigma = r2 + a2 * torch.cos(theta).square()
    delta = r2 - 2.0 * M * r + a2
    big_a = (r2 + a2).square() - a2 * delta * sin2

    g_tt = -(1.0 - 2.0 * M * r / sigma)
    g_tphi = -2.0 * M * a * r * sin2 / sigma
    g_rr = sigma / delta
    g_thetatheta = sigma
    g_phiphi = big_a * sin2 / sigma
    return g_tt, g_tphi, g_rr, g_thetatheta, g_phiphi


def kerr_inverse_metric(r: Tensor, theta: Tensor, M: float, a: float) -> tuple[Tensor, ...]:
    """Return the five non-zero inverse Kerr metric components."""
    r2 = r.square()
    a2 = a * a
    sin2 = torch.sin(theta).square().clamp_min(1e-12)
    sigma = r2 + a2 * torch.cos(theta).square()
    delta = r2 - 2.0 * M * r + a2
    big_a = (r2 + a2).square() - a2 * delta * sin2
    denom = delta * sigma

    g_tt = -big_a / denom
    g_tphi = -2.0 * M * r * a / denom
    g_rr = delta / sigma
    g_thetatheta = 1.0 / sigma
    g_phiphi = (delta - a2 * sin2) / (denom * sin2)
    return g_tt, g_tphi, g_rr, g_thetatheta, g_phiphi


def hamiltonian(state: Tensor, M: float = 1.0, a: float = 0.9) -> Tensor:
    """Evaluate the null super-Hamiltonian for each photon."""
    r, theta = state[..., 1], state[..., 2]
    p_t, p_r, p_theta, p_phi = (state[..., i] for i in range(4, 8))
    g_tt, g_tphi, g_rr, g_thetatheta, g_phiphi = kerr_inverse_metric(r, theta, M, a)
    return 0.5 * (
        g_tt * p_t.square()
        + 2.0 * g_tphi * p_t * p_phi
        + g_rr * p_r.square()
        + g_thetatheta * p_theta.square()
        + g_phiphi * p_phi.square()
    )


def kerr_derivatives(state: Tensor, M: float = 1.0, a: float = 0.9) -> Tensor:
    """Vectorized Hamilton equations for null Kerr geodesics."""
    r = state[..., 1]
    theta = state[..., 2]
    p_t = state[..., 4]
    p_r = state[..., 5]
    p_theta = state[..., 6]
    p_phi = state[..., 7]

    r2 = r.square()
    a2 = a * a
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)
    sin2_theta = sin_theta.square().clamp_min(1e-12)
    cos2_theta = cos_theta.square()

    sigma = r2 + a2 * cos2_theta
    delta = r2 - 2.0 * M * r + a2
    inv_sigma = sigma.reciprocal()
    inv_delta = delta.reciprocal()
    inv_sin2 = sin2_theta.reciprocal()

    big_a = (r2 + a2).square() - delta * a2 * sin2_theta
    g_tt = -big_a * inv_delta * inv_sigma
    g_rr = delta * inv_sigma
    g_thetatheta = inv_sigma
    g_phiphi = (delta - a2 * sin2_theta) * inv_delta * inv_sigma * inv_sin2
    g_tphi = -2.0 * M * r * a * inv_delta * inv_sigma

    d_t = g_tt * p_t + g_tphi * p_phi
    d_r = g_rr * p_r
    d_theta = g_thetatheta * p_theta
    d_phi = g_tphi * p_t + g_phiphi * p_phi

    d_sigma_dr = 2.0 * r
    d_sigma_dtheta = -a2 * torch.sin(2.0 * theta)
    d_delta_dr = 2.0 * r - 2.0 * M

    inv_sigma2 = inv_sigma.square()
    dr_g_rr = (d_delta_dr * sigma - delta * d_sigma_dr) * inv_sigma2
    dtheta_g_rr = -delta * d_sigma_dtheta * inv_sigma2
    dr_g_thetatheta = -d_sigma_dr * inv_sigma2
    dtheta_g_thetatheta = -d_sigma_dtheta * inv_sigma2

    k = -2.0 * M * r * a
    dk_dr = -2.0 * M * a
    denom = delta * sigma
    denom2 = denom.square()
    d_denom_dr = d_delta_dr * sigma + delta * d_sigma_dr
    dr_g_tphi = (dk_dr * denom - k * d_denom_dr) / denom2
    dtheta_g_tphi = -k * delta * d_sigma_dtheta / denom2

    num_tt = -big_a
    d_num_tt_dr = -(4.0 * r * (r2 + a2) - d_delta_dr * a2 * sin2_theta)
    d_num_tt_dtheta = 2.0 * delta * a2 * sin_theta * cos_theta
    dr_g_tt = (d_num_tt_dr * denom - num_tt * d_denom_dr) / denom2
    dtheta_g_tt = (
        d_num_tt_dtheta * denom - num_tt * delta * d_sigma_dtheta
    ) / denom2

    num_phiphi = delta - a2 * sin2_theta
    denom_phiphi = delta * sigma * sin2_theta
    d_num_phiphi_dr = d_delta_dr
    d_num_phiphi_dtheta = -2.0 * a2 * sin_theta * cos_theta
    d_denom_phiphi_dr = (
        d_delta_dr * sigma * sin2_theta + delta * d_sigma_dr * sin2_theta
    )
    d_denom_phiphi_dtheta = (
        delta * d_sigma_dtheta * sin2_theta
        + 2.0 * delta * sigma * sin_theta * cos_theta
    )
    dr_g_phiphi = (
        d_num_phiphi_dr * denom_phiphi - num_phiphi * d_denom_phiphi_dr
    ) / denom_phiphi.square()
    dtheta_g_phiphi = (
        d_num_phiphi_dtheta * denom_phiphi
        - num_phiphi * d_denom_phiphi_dtheta
    ) / denom_phiphi.square()

    d_p_r = -0.5 * (
        dr_g_tt * p_t.square()
        + dr_g_rr * p_r.square()
        + dr_g_thetatheta * p_theta.square()
        + dr_g_phiphi * p_phi.square()
        + 2.0 * dr_g_tphi * p_t * p_phi
    )
    d_p_theta = -0.5 * (
        dtheta_g_tt * p_t.square()
        + dtheta_g_rr * p_r.square()
        + dtheta_g_thetatheta * p_theta.square()
        + dtheta_g_phiphi * p_phi.square()
        + 2.0 * dtheta_g_tphi * p_t * p_phi
    )

    zeros = torch.zeros_like(p_t)
    return torch.stack(
        (d_t, d_r, d_theta, d_phi, zeros, d_p_r, d_p_theta, zeros), dim=-1
    )


def rk4_step(state: Tensor, step: float | Tensor, M: float, a: float) -> Tensor:
    """Advance a batch of photons by one fourth-order Runge-Kutta step."""
    if isinstance(step, Tensor) and step.ndim == state.ndim - 1:
        step = step.unsqueeze(-1)
    k1 = kerr_derivatives(state, M, a)
    k2 = kerr_derivatives(state + 0.5 * step * k1, M, a)
    k3 = kerr_derivatives(state + 0.5 * step * k2, M, a)
    k4 = kerr_derivatives(state + step * k3, M, a)
    return state + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk45_step(state: Tensor, step: float | Tensor, M: float, a: float) -> tuple[Tensor, Tensor]:
    """Dormand-Prince 5(4) step and its embedded local-error estimate."""
    if isinstance(step, Tensor) and step.ndim == state.ndim - 1:
        step = step.unsqueeze(-1)
    k1 = kerr_derivatives(state, M, a)
    k2 = kerr_derivatives(state + step * (1.0 / 5.0) * k1, M, a)
    k3 = kerr_derivatives(
        state + step * ((3.0 / 40.0) * k1 + (9.0 / 40.0) * k2), M, a
    )
    k4 = kerr_derivatives(
        state
        + step
        * ((44.0 / 45.0) * k1 - (56.0 / 15.0) * k2 + (32.0 / 9.0) * k3),
        M,
        a,
    )
    k5 = kerr_derivatives(
        state
        + step
        * (
            (19372.0 / 6561.0) * k1
            - (25360.0 / 2187.0) * k2
            + (64448.0 / 6561.0) * k3
            - (212.0 / 729.0) * k4
        ),
        M,
        a,
    )
    k6 = kerr_derivatives(
        state
        + step
        * (
            (9017.0 / 3168.0) * k1
            - (355.0 / 33.0) * k2
            + (46732.0 / 5247.0) * k3
            + (49.0 / 176.0) * k4
            - (5103.0 / 18656.0) * k5
        ),
        M,
        a,
    )
    fifth_order = state + step * (
        (35.0 / 384.0) * k1
        + (500.0 / 1113.0) * k3
        + (125.0 / 192.0) * k4
        - (2187.0 / 6784.0) * k5
        + (11.0 / 84.0) * k6
    )
    k7 = kerr_derivatives(fifth_order, M, a)
    fourth_order = state + step * (
        (5179.0 / 57600.0) * k1
        + (7571.0 / 16695.0) * k3
        + (393.0 / 640.0) * k4
        - (92097.0 / 339200.0) * k5
        + (187.0 / 2100.0) * k6
        + (1.0 / 40.0) * k7
    )
    return fifth_order, fifth_order - fourth_order


def generate_zamo_rays(
    camera: TorchCamera,
    M: float,
    a: float,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Generate exactly null photon momenta in a local ZAMO tetrad.

    A past-directed unit-energy photon is constructed in the orthonormal
    frame of a zero-angular-momentum observer, then transformed to canonical
    Boyer-Lindquist momenta.  Past-directed rays are required for a true
    backward renderer, especially in rotating spacetimes where simply aiming
    a future-directed ray toward the scene traces a different orbit.
    """
    if not (0.0 <= abs(a) < M):
        raise ValueError("Kerr spin must satisfy |a| < M")

    width, height = camera.resolution
    r = torch.as_tensor(camera.radius, device=device, dtype=dtype)
    theta = torch.as_tensor(camera.inclination, device=device, dtype=dtype)
    phi = torch.as_tensor(camera.azimuth, device=device, dtype=dtype)

    sin_theta, cos_theta = torch.sin(theta), torch.cos(theta)
    sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)
    position = r * torch.stack(
        (sin_theta * cos_phi, sin_theta * sin_phi, cos_theta)
    )
    forward = -position / torch.linalg.vector_norm(position)
    world_up = torch.tensor((0.0, 0.0, 1.0), device=device, dtype=dtype)
    if abs(float(torch.dot(forward, world_up).detach().cpu())) > 0.99:
        world_up = torch.tensor((0.0, 1.0, 0.0), device=device, dtype=dtype)
    right = torch.linalg.cross(forward, world_up)
    right = right / torch.linalg.vector_norm(right)
    up = torch.linalg.cross(right, forward)

    screen_height = 2.0 * math.tan(math.radians(camera.fov) / 2.0)
    screen_width = screen_height * width / height
    x = torch.linspace(-screen_width / 2.0, screen_width / 2.0, width, device=device, dtype=dtype)
    y = torch.linspace(
        screen_height / 2.0,
        -screen_height / 2.0,
        height,
        device=device,
        dtype=dtype,
    )
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    directions = (
        forward
        + grid_x.reshape(-1, 1) * right
        + grid_y.reshape(-1, 1) * up
    )
    directions = directions / torch.linalg.vector_norm(directions, dim=1, keepdim=True)

    e_r = torch.stack((sin_theta * cos_phi, sin_theta * sin_phi, cos_theta))
    e_theta = torch.stack((cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta))
    e_phi = torch.stack((-sin_phi, cos_phi, torch.zeros_like(phi)))
    n_r = directions @ e_r
    n_theta = directions @ e_theta
    n_phi = directions @ e_phi

    r2 = r.square()
    a2 = a * a
    sin2 = sin_theta.square()
    sigma = r2 + a2 * cos_theta.square()
    delta = r2 - 2.0 * M * r + a2
    big_a = (r2 + a2).square() - a2 * delta * sin2
    lapse = torch.sqrt(sigma * delta / big_a)
    frame_drag = 2.0 * M * a * r / big_a

    p_t_contravariant = -lapse.reciprocal().expand_as(n_r)
    p_r_contravariant = n_r * torch.sqrt(delta / sigma)
    p_theta_contravariant = n_theta / torch.sqrt(sigma)
    p_phi_contravariant = (
        -frame_drag / lapse + n_phi * torch.sqrt(sigma / big_a) / sin_theta
    )

    g_tt, g_tphi, g_rr, g_thetatheta, g_phiphi = kerr_metric_covariant(
        r, theta, M, a
    )
    p_t = g_tt * p_t_contravariant + g_tphi * p_phi_contravariant
    p_r = g_rr * p_r_contravariant
    p_theta = g_thetatheta * p_theta_contravariant
    p_phi = g_tphi * p_t_contravariant + g_phiphi * p_phi_contravariant

    count = width * height
    zeros = torch.zeros(count, device=device, dtype=dtype)
    return torch.stack(
        (
            zeros,
            r.expand(count),
            theta.expand(count),
            phi.expand(count),
            p_t,
            p_r,
            p_theta,
            p_phi,
        ),
        dim=1,
    )


def kerr_isco(M: float, a: float) -> float:
    """Equatorial ISCO radius for an orbit with positive angular velocity."""
    if not (abs(a) < M):
        raise ValueError("Kerr spin must satisfy |a| < M")
    chi = a / M
    z1 = 1.0 + (1.0 - chi * chi) ** (1.0 / 3.0) * (
        (1.0 + chi) ** (1.0 / 3.0) + (1.0 - chi) ** (1.0 / 3.0)
    )
    z2 = math.sqrt(3.0 * chi * chi + z1 * z1)
    branch = 1.0 if chi >= 0.0 else -1.0
    return M * (
        3.0 + z2 - branch * math.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))
    )
