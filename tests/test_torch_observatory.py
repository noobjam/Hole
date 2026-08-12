import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.mps_renderer import MPSRenderer, ObservatoryConfig, RayStatus, RenderResult
from src.physics import get_derivatives_kerr_vectorized
from src.torch_physics import (
    TorchCamera,
    generate_zamo_rays,
    hamiltonian,
    kerr_derivatives,
    kerr_isco,
)


class TorchPhysicsTests(unittest.TestCase):
    def test_zamo_camera_produces_past_directed_null_rays(self) -> None:
        rays = generate_zamo_rays(
            TorchCamera(resolution=(48, 28)), 1.0, 0.94, "cpu", torch.float64
        )
        constraint = hamiltonian(rays, 1.0, 0.94)
        coordinate_time_direction = kerr_derivatives(rays, 1.0, 0.94)[:, 0]

        self.assertLess(float(constraint.abs().max()), 1e-12)
        self.assertTrue(bool(torch.all(coordinate_time_direction < 0.0)))

    def test_torch_derivatives_match_existing_numpy_equations(self) -> None:
        generator = np.random.default_rng(7)
        state = np.zeros((64, 8), dtype=np.float64)
        state[:, 1] = generator.uniform(2.2, 30.0, len(state))
        state[:, 2] = generator.uniform(0.2, math.pi - 0.2, len(state))
        state[:, 4:] = generator.normal(size=(len(state), 4))

        expected = get_derivatives_kerr_vectorized(state, 1.0, 0.94)
        actual = kerr_derivatives(torch.from_numpy(state), 1.0, 0.94).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_spin_dependent_isco_matches_known_limits(self) -> None:
        self.assertAlmostEqual(kerr_isco(1.0, 0.0), 6.0, places=12)
        self.assertAlmostEqual(kerr_isco(1.0, 0.9), 2.3208830418, places=9)
        self.assertAlmostEqual(kerr_isco(1.0, -0.9), 8.7173522796, places=9)


class ObservatoryTests(unittest.TestCase):
    def test_tiny_render_exposes_scientific_layers(self) -> None:
        camera = TorchCamera(
            radius=20.0,
            inclination=math.radians(78.0),
            fov=45.0,
            resolution=(40, 24),
        )
        config = ObservatoryConfig(max_steps=450, step_size=0.45)
        renderer = MPSRenderer(camera, config, "cpu")
        result = renderer.render(observation_time=20.0)

        self.assertEqual(result.rgb.shape, (24, 40, 3))
        self.assertEqual(result.redshift.shape, (24, 40))
        self.assertEqual(result.delay.shape, (24, 40))
        self.assertTrue(np.any(result.status == int(RayStatus.HORIZON)))
        self.assertTrue(np.any(result.status == int(RayStatus.SKY)))
        disk = result.status == int(RayStatus.DISK)
        self.assertTrue(np.any(disk))
        self.assertTrue(np.all(np.isfinite(result.redshift[disk])))
        self.assertTrue(np.all(result.delay[disk] >= 0.0))
        self.assertFalse(np.any(result.status == int(RayStatus.INVALID)))
        self.assertFalse(np.any(result.status == int(RayStatus.EXHAUSTED)))
        self.assertLess(float(np.nanquantile(result.constraint_error[disk], 0.99)), 1e-4)
        self.assertLess(result.metadata["initial_constraint_max"], 1e-5)

        transfer = renderer.prepare_transfer(result)
        later = renderer.reshade(transfer, observation_time=60.0)
        sky = result.status == int(RayStatus.SKY)
        np.testing.assert_allclose(later[sky], result.rgb[sky])
        self.assertGreater(float(np.max(np.abs(later[disk] - result.rgb[disk]))), 0.1)
        self.assertTrue(np.isfinite(renderer.observed_flux(transfer, 60.0)))

        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "beauty.png"
            layers_path = Path(directory) / "transfer.npz"
            result.save(image_path, layers_path)
            loaded = RenderResult.load(image_path, layers_path)
            np.testing.assert_array_equal(loaded.status, result.status)
            np.testing.assert_allclose(
                loaded.emission_azimuth[disk], result.emission_azimuth[disk]
            )


if __name__ == "__main__":
    unittest.main()
