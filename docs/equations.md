# General Relativity Equations for Black Hole Simulation

We use the Schwarzschild metric to describe spacetime around a static, non-rotating black hole.

## 1. The Metric
The line element in Schwarzschild coordinates $(t, r, \theta, \phi)$ is (using $G=c=1$):

$$
ds^2 = -\left(1 - \frac{2M}{r}\right)dt^2 + \left(1 - \frac{2M}{r}\right)^{-1}dr^2 + r^2 d\Omega^2
$$

where $d\Omega^2 = d\theta^2 + \sin^2\theta d\phi^2$.

The non-zero components of the inverse metric $g^{\mu\nu}$ are:
$$
\begin{aligned}
g^{tt} &= -\left(1 - \frac{2M}{r}\right)^{-1} \\
g^{rr} &= \left(1 - \frac{2M}{r}\right) \\
g^{\theta\theta} &= \frac{1}{r^2} \\
g^{\phi\phi} &= \frac{1}{r^2 \sin^2\theta}
\end{aligned}
$$

## 2. Hamiltonian Formulation
For light rays (null geodesics), we use the Hamiltonian $\mathcal{H} = \frac{1}{2} g^{\mu\nu} p_\mu p_\nu = 0$.

$$
\mathcal{H} = \frac{1}{2} \left[ -\left(1 - \frac{2M}{r}\right)^{-1} p_t^2 + \left(1 - \frac{2M}{r}\right) p_r^2 + \frac{1}{r^2} p_\theta^2 + \frac{1}{r^2 \sin^2\theta} p_\phi^2 \right]
$$

## 3. Equations of Motion
We solve Hamilton's equations:
$$
\dot{x}^\mu = \frac{\partial \mathcal{H}}{\partial p_\mu} = g^{\mu\nu} p_\nu
$$
$$
\dot{p}_\mu = -\frac{\partial \mathcal{H}}{\partial x^\mu} = -\frac{1}{2} (\partial_\mu g^{\alpha\beta}) p_\alpha p_\beta
$$

### Coordinate Derivatives ($\dot{x}^\mu$)
$$
\begin{aligned}
\dot{t} &= g^{tt} p_t = -\left(1 - \frac{2M}{r}\right)^{-1} p_t \\
\dot{r} &= g^{rr} p_r = \left(1 - \frac{2M}{r}\right) p_r \\
\dot{\theta} &= g^{\theta\theta} p_\theta = \frac{p_\theta}{r^2} \\
\dot{\phi} &= g^{\phi\phi} p_\phi = \frac{p_\phi}{r^2 \sin^2\theta}
\end{aligned}
$$

### Momentum Derivatives ($\dot{p}_\mu$)
Due to symmetries, $t$ and $\phi$ are cyclic coordinates:
$$
\dot{p}_t = 0 \implies p_t = -E \quad (\text{Energy})
$$
$$
\dot{p}_\phi = 0 \implies p_\phi = L_z \quad (\text{Angular Momentum})
$$

For $r$ and $\theta$:
$$
\dot{p}_r = -\frac{1}{2} \left[ \frac{\partial g^{tt}}{\partial r} p_t^2 + \frac{\partial g^{rr}}{\partial r} p_r^2 + \frac{\partial g^{\theta\theta}}{\partial r} p_\theta^2 + \frac{\partial g^{\phi\phi}}{\partial r} p_\phi^2 \right]
$$
Note: $\frac{\partial}{\partial r}(1 - 2M/r) = \frac{2M}{r^2}$.
So, $\frac{\partial g^{tt}}{\partial r} = -\frac{2M/r^2}{(1-2M/r)^2}$, $\frac{\partial g^{rr}}{\partial r} = \frac{2M}{r^2}$, etc.

$$
\dot{p}_\theta = -\frac{1}{2} \frac{\partial g^{\phi\phi}}{\partial \theta} p_\phi^2 = -\frac{1}{2} \frac{1}{r^2} (-2 \frac{\cos\theta}{\sin^3\theta}) p_\phi^2 = \frac{\cos\theta}{r^2 \sin^3\theta} p_\phi^2
$$

These are the coupled ODEs we will integrate numerically using Runge-Kutta 4 (RK4).
