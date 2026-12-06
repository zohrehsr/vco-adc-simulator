"""Unit tests for vcoadc.vco module."""

import math

import numpy as np
import pytest

from vcoadc.vco import VCOConfig, VCOState, VCOTuningCurve, simulate_vco_phase

# ---------------------------------------------------------------------------
# VCOConfig
# ---------------------------------------------------------------------------


class TestVCOConfig:
    def test_valid_creation(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        assert cfg.f0 == 500e6
        assert cfg.Kvco == 100e6
        assert cfg.alpha2 == 0.0
        assert cfg.alpha3 == 0.0

    def test_negative_f0_raises(self):
        with pytest.raises(ValueError, match="f0 must be positive"):
            VCOConfig(f0=-1e6, Kvco=100e6)

    def test_zero_kvco_raises(self):
        with pytest.raises(ValueError, match="Kvco must be positive"):
            VCOConfig(f0=500e6, Kvco=0.0)

    def test_default_f_max_is_10_f0(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        assert cfg.f_max == pytest.approx(5e9)

    def test_linear_frequency_at_zero(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        assert cfg.frequency(0.0) == pytest.approx(500e6)

    def test_linear_frequency_positive_vc(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        assert cfg.frequency(1.0) == pytest.approx(600e6)

    def test_linear_frequency_negative_vc(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        assert cfg.frequency(-1.0) == pytest.approx(400e6)

    def test_frequency_clamped_at_f_min(self):
        cfg = VCOConfig(f0=100e6, Kvco=200e6, f_min=50e6)
        # At Vc = -1 V: f = 100 - 200 = -100 MHz → clamped to 50 MHz
        assert cfg.frequency(-5.0) == pytest.approx(50e6)

    def test_frequency_clamped_at_f_max(self):
        cfg = VCOConfig(f0=100e6, Kvco=200e6, f_max=250e6)
        assert cfg.frequency(10.0) == pytest.approx(250e6)

    def test_nonlinear_frequency_alpha2(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=10e6)
        # f(1.0) = 500 + 100*1 + 10*1² = 610 MHz
        assert cfg.frequency(1.0) == pytest.approx(610e6)

    def test_nonlinear_frequency_alpha3(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha3=5e6)
        # f(1.0) = 500 + 100 + 5 = 605 MHz
        assert cfg.frequency(1.0) == pytest.approx(605e6)

    def test_frequency_vectorised(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        vc = np.array([-1.0, 0.0, 1.0])
        f = cfg.frequency(vc)
        expected = np.array([400e6, 500e6, 600e6])
        np.testing.assert_allclose(f, expected)

    def test_kvco_local_at_zero_equals_nominal(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=5e6, alpha3=2e6)
        # At Vc=0: d/dVc = Kvco + 0 + 0 = Kvco
        assert cfg.kvco_local(0.0) == pytest.approx(100e6)

    def test_kvco_local_alpha2_contribution(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=10e6)
        # At Vc=1: d/dVc = 100 + 2*10*1 = 120 MHz/V
        assert cfg.kvco_local(1.0) == pytest.approx(120e6)

    def test_repr_contains_f0(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        assert "5e+08" in repr(cfg) or "500" in repr(cfg)


# ---------------------------------------------------------------------------
# VCOTuningCurve
# ---------------------------------------------------------------------------


class TestVCOTuningCurve:
    def test_compute_returns_tuning_curve(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        curve = VCOTuningCurve.compute(cfg, vin_range=(-1.0, 1.0), n_points=101)
        assert isinstance(curve, VCOTuningCurve)
        assert len(curve.voltages) == 101

    def test_frequency_at_zero_voltage(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        curve = VCOTuningCurve.compute(cfg)
        # Voltage closest to 0
        idx = np.argmin(np.abs(curve.voltages))
        assert curve.frequencies[idx] == pytest.approx(500e6, rel=1e-3)

    def test_linear_vco_has_zero_inl(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)  # perfectly linear
        curve = VCOTuningCurve.compute(cfg, n_points=201)
        assert curve.inl_hz_max() == pytest.approx(0.0, abs=1.0)  # < 1 Hz

    def test_nonlinear_vco_has_nonzero_inl(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=20e6)
        curve = VCOTuningCurve.compute(cfg)
        assert curve.inl_hz_max() > 1e3  # > 1 kHz

    def test_kvco_at_interpolation(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        curve = VCOTuningCurve.compute(cfg)
        kv = curve.kvco_at(0.0)
        assert kv == pytest.approx(100e6, rel=0.01)

    def test_inl_pct_linear_is_zero(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        curve = VCOTuningCurve.compute(cfg, n_points=101)
        assert curve.inl_pct() == pytest.approx(0.0, abs=0.01)

    def test_repr_contains_inl(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=5e6)
        curve = VCOTuningCurve.compute(cfg)
        assert "INL" in repr(curve)


# ---------------------------------------------------------------------------
# VCOState
# ---------------------------------------------------------------------------


class TestVCOState:
    def test_initial_state(self):
        s = VCOState()
        assert s.phase_rad == 0.0
        assert s.time_s == 0.0
        assert s.sample_idx == 0

    def test_reset(self):
        s = VCOState(phase_rad=10.0, time_s=1e-3, sample_idx=100)
        s.reset()
        assert s.phase_rad == 0.0
        assert s.sample_idx == 0


# ---------------------------------------------------------------------------
# simulate_vco_phase
# ---------------------------------------------------------------------------


class TestSimulateVCOPhase:
    def test_returns_array_length_N_plus_1(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        vin = np.zeros(100)
        phi = simulate_vco_phase(cfg, vin, fs=1e6)
        assert len(phi) == 101

    def test_initial_phase_is_zero(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        vin = np.zeros(50)
        phi = simulate_vco_phase(cfg, vin, fs=1e6)
        assert phi[0] == 0.0

    def test_phase_increases_monotonically_for_dc_input(self):
        cfg = VCOConfig(f0=500e6, Kvco=100e6)
        vin = np.full(200, 0.5)
        phi = simulate_vco_phase(cfg, vin, fs=1e9, add_phase_noise=False)
        assert np.all(np.diff(phi) > 0)

    def test_phase_rate_matches_frequency(self):
        """Phase per sample should be 2π*f/fs."""
        f0 = 100e6
        fs = 1e9
        cfg = VCOConfig(f0=f0, Kvco=50e6)
        vin = np.zeros(1000)
        phi = simulate_vco_phase(cfg, vin, fs=fs, add_phase_noise=False)
        expected_dphi = 2.0 * math.pi * f0 / fs
        actual_dphi = float(np.mean(np.diff(phi)))
        assert actual_dphi == pytest.approx(expected_dphi, rel=1e-6)

    def test_nonzero_initial_phase(self):
        cfg = VCOConfig(f0=100e6, Kvco=50e6)
        vin = np.zeros(100)
        phi = simulate_vco_phase(
            cfg, vin, fs=1e9, initial_phase=math.pi, add_phase_noise=False
        )
        assert phi[0] == pytest.approx(math.pi)

    def test_phase_noise_adds_variance(self):
        cfg = VCOConfig(f0=100e6, Kvco=50e6, phase_noise_S0=1e-10)
        vin = np.zeros(10000)
        rng = np.random.default_rng(0)
        phi_noisy = simulate_vco_phase(cfg, vin, fs=1e9, add_phase_noise=True, rng=rng)
        phi_clean = simulate_vco_phase(cfg, vin, fs=1e9, add_phase_noise=False)
        # Noisy phase should have higher variance in increments
        assert np.std(np.diff(phi_noisy)) > np.std(np.diff(phi_clean))

    def test_2d_input_raises(self):
        cfg = VCOConfig(f0=100e6, Kvco=50e6)
        with pytest.raises(ValueError, match="1-D"):
            simulate_vco_phase(cfg, np.ones((10, 10)), fs=1e9)

    def test_negative_fs_raises(self):
        cfg = VCOConfig(f0=100e6, Kvco=50e6)
        with pytest.raises(ValueError, match="positive"):
            simulate_vco_phase(cfg, np.zeros(10), fs=-1e6)
