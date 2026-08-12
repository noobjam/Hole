# MPS Kerr Observatory

The MPS observatory is a backward, time-resolved Kerr renderer implemented with
Torch tensors. It targets Apple Metal through the `mps` device and retains a CPU
path for deterministic tests.

## Physical model

Camera photons are created in the orthonormal tetrad of a local
zero-angular-momentum observer (ZAMO). They are past-directed and satisfy the
null constraint

$$
\mathcal H = \frac{1}{2}g^{\mu\nu}p_\mu p_\nu = 0.
$$

The renderer integrates Hamilton's equations with an embedded Dormand-Prince
RK45 method. Each ray adjusts its affine step from a local error estimate, while
the saved Hamiltonian-error layer makes numerical drift visible.

The inner disk boundary is the spin-dependent equatorial ISCO. Disk matter uses
the prograde circular-orbit angular velocity

$$
\Omega = \frac{\sqrt M}{r^{3/2} + a\sqrt M}.
$$

At a disk intersection, the invariant frequency-transfer factor is

$$
g = \frac{\nu_\mathrm{obs}}{\nu_\mathrm{emit}}
  = \frac{1}{u^t_\mathrm{emit}(p_t + \Omega p_\phi)},
$$

where the sign reflects the past-directed rays used by the backward tracer. The
three output color channels sample a red, green, and blue frequency from a
zero-torque thin-disk temperature profile and apply the invariant
$I_\nu/\nu^3$ transfer.

## Retarded-time hotspot

The disk contains a Gaussian hotspot on a circular orbit. A pixel that reaches
the disk with coordinate travel delay $\Delta t$ samples the emitter at

$$
t_\mathrm{emit} = t_\mathrm{observation} - \Delta t.
$$

Strongly lensed paths therefore show the same source at different orbital
phases. The `image_order` layer counts earlier equatorial crossings and exposes
higher-order images close to the photon ring.

## Output layers

The compressed `.npz` file contains arrays with the requested image resolution:

- `status`: horizon, sky, disk, exhausted, or invalid ray classification;
- `redshift`: invariant frequency ratio $g$ for disk rays;
- `delay`: coordinate light-travel delay in units of $GM/c^3$;
- `emission_radius`: Boyer-Lindquist disk-intersection radius in units of $M$;
- `image_order`: number of earlier equatorial-plane crossings;
- `constraint_error`: absolute null-Hamiltonian error at the terminal event.

Metadata in the same file records the device, spin, ISCO, observation time,
escape radius, integration attempts, and rejected adaptive steps.

## Transfer-map films

The Kerr spacetime, observer, and disk plane are stationary, so the expensive
geodesic trace does not need to be repeated for every movie frame. The video
pipeline caches each pixel's emission radius, azimuth, redshift, travel delay,
and image order on the MPS device. Only the retarded-time emission model is
evaluated for later frames.

The default film spans 120 geometric time units over 24 seconds at 24 fps. Its
dashboard combines the beauty render with static frequency-shift and delay maps
plus a live, integrated observed-light curve. It is encoded as H.264/yuv420p
with fast-start metadata for normal browser and QuickTime playback.

## Commands

```bash
# Apple GPU render
venv/bin/python -m src.process_mps --device mps

# Fast preview at a later observation time
venv/bin/python -m src.process_mps \
  --device mps --width 320 --height 180 --time 40

# 24-second, 1280x720 observatory film
venv/bin/python -m src.process_mps_video --device mps

# Re-shade a new timeline from the existing transfer map
venv/bin/python -m src.process_mps_video \
  --device mps --reuse-transfer --time-start 120 --time-span 120

# See every physical and numerical control
venv/bin/python -m src.process_mps --help

# CPU verification suite
venv/bin/python -m unittest discover -v
```
