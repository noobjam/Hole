# General Relativistic Black Hole Ray Tracer

A high-performance, Python-based physics simulator that visualizes a Kerr (rotating) black hole using backward ray tracing. This project solves the geodesic equations for light rays in the curved spacetime described by the Kerr metric, rendering realistic visual effects such as gravitational lensing, the Einstein ring, and the relativistic Doppler beaming of the accretion disk.

## Features

-   **Kerr Spacetime Simulation**: Fully supports rotating black holes ($a > 0$).
-   **Backward Ray Tracing**: Traces rays from the camera back to the source (skybox or accretion disk).
-   **4th-Order Runge-Kutta Integration**: Precise numerical integration of the geodesic equations.
-   **Accretion Disk Rendering**:
    -   Volumetric-like appearance with temperature gradients.
    -   **Relativistic Doppler Beaming**: Asymmetric brightening of the disk (matter moving towards the observer appears brighter and bluer).
    -   **Gravitational Redshift**: Light climbing out of the gravity well is redshifted.
-   **Procedural Skybox**: A grid-based background to visualize spatial curvature and lensing.
-   **Multi-Core Rendering**: Parallelized rendering pipeline for high-resolution video generation.

---

## Usage

### 1. Prerequisites

Ensure you have Python 3.8+ installed. Install dependencies:

```bash
pip install numpy matplotlib opencv-python pillow
```

### 2. Rendering a Single Image

To render a single high-quality frame for preview:

```bash
python3 src/process_single.py
```

This will generate `blackhole_render.png` in the root directory.

### 3. Rendering a Video

To render a full cinematic flyby animation (this uses all available CPU cores):

```bash
python3 src/process_video.py
```

This will:
1.  Render frames to `frames_epic/`.
2.  Compile them into `blackhole_enhanced.mp4`.

---

## Mathematical Background

### 1. The Kerr Metric

The geometry of spacetime around a rotating black hole of mass $M$ and angular momentum $J$ is described by the **Kerr Metric**. In Boyer-Lindquist coordinates $(t, r, \theta, \phi)$, the line element $ds^2$ is given by (using natural units $G=c=1$):

$$
ds^2 = -\left(1 - \frac{2Mr}{\Sigma}\right) dt^2 - \frac{4Mra \sin^2\theta}{\Sigma} dt d\phi + \frac{\Sigma}{\Delta} dr^2 + \Sigma d\theta^2 + \left(r^2 + a^2 + \frac{2Mra^2 \sin^2\theta}{\Sigma}\right) \sin^2\theta d\phi^2
$$

Where:
-   **Spin Parameter**: $a = J/M$
-   $\Sigma = r^2 + a^2 \cos^2\theta$
-   $\Delta = r^2 - 2Mr + a^2$

### 2. Equations of Motion (Geodesics)

Light travels along **null geodesics** where $ds^2 = 0$. The path of a photon parameterized by an affine parameter $\lambda$ is governed by the geodesic equation:

$$
\frac{d^2 x^\mu}{d\lambda^2} + \Gamma^\mu_{\alpha\beta} \frac{dx^\alpha}{d\lambda} \frac{dx^\beta}{d\lambda} = 0
$$

However, instead of computing Christoffel symbols $\Gamma^\mu_{\alpha\beta}$ directly (which is computationally expensive), we use the Hamiltonian formalism. The super-Hamiltonian for null geodesics is:

$$
\mathcal{H} = \frac{1}{2} g^{\mu\nu} p_\mu p_\nu = 0
$$

The equations of motion are Hamilton's equations:

$$
\frac{dx^\mu}{d\lambda} = \frac{\partial \mathcal{H}}{\partial p_\mu} = g^{\mu\nu} p_\nu
$$

$$
\frac{dp_\mu}{d\lambda} = -\frac{\partial \mathcal{H}}{\partial x^\mu} = -\frac{1}{2} (\partial_\mu g^{\alpha\beta}) p_\alpha p_\beta
$$

Our integrator (`src/integrator.py`) solves this system of 8 coupled ODEs (4 for position, 4 for momentum).

### 3. Conserved Quantities

Because the metric is independent of $t$ and $\phi$ (stationary and axisymmetric), two components of the momentum are constant:
-   **Energy**: $E = -p_t$ (constant)
-   **Angular Momentum**: $L_z = p_\phi$ (constant)

These are used to validate the simulation and optimize calculations (e.g., impact parameter culling).

### 4. Visual Effects

#### Gravitational Lensing
Light rays passing close to the black hole are bent by the curved spacetime. Rays that would have missed the hole can be captured, and rays from behind the hole can be bent around it, making the background visible "inside" the Einstein ring.

#### Relativistic Beaming (Doppler Effect)
Matter in the accretion disk rotates at relativistic speeds (approaching $c$). Light emitted by matter moving **towards** the observer is:
-   **Blue-shifted** (higher frequency/energy).
-   **Boosted in brightness** (beaming effect).

Conversely, matter moving **away** is red-shifted and dimmer. The Doppler factor $D$ is approximated by:

$$
D = \frac{1}{\gamma(1 - v_{\parallel})}
$$

Where $\gamma$ is the Lorentz factor and $v_{\parallel}$ is the velocity component along the line of sight.

#### Gravitational Redshift
Light emitted from deep within the gravity well loses energy as it climbs out, shifting to longer wavelengths (Redshift).

$$
\frac{\nu_{obs}}{\nu_{emit}} = \sqrt{\frac{g_{tt}(r_{emit})}{g_{tt}(\infty)}}
$$

---

## File Structure

-   `src/physics.py`: Contains the vectorized Kerr metric derivatives and physics constants.
-   `src/renderer.py`: Core rendering logic (ray generation, culling, integration, coloring).
-   `src/integrator.py`: Numerical RK4 solver.
-   `src/camera.py`: Camera system and coordinate transformations.
-   `src/skybox.py`: Procedural celestial background.
-   `src/process_single.py`: Script to render a single still image.
-   `src/process_video.py`: Script to render a full video sequence using multiprocessing.

---

## License

MIT License.
