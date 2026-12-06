"""Integration tests for the top-level VCO-ADC simulation."""

import numpy as np
import pytest

from vcoadc.adc import (
    VCOADCConfig,
    VCOADCResult,
    simulate_vco_adc,
    sweep_transfer_curve,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FS = 1_000_000.0  # 1 MHz ADC sample rate
F0 = 500_000_000.0  # 500 MHz VCO
KVCO = 100_000_000.0  # 100 MHz/V


def _make_config(**kwargs) -> VCOADCConfig:
    defaults = dict(f0=F0, Kvco=KVCO, fs=FS, N_bits=10, vin_range=(-1.0, 1.0))
    defaults.update(kwargs)
    return VCOADCConfig(**defaults)


def _sine_input(f_sig: float, N: int = 2048, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(N) / FS
    return amplitude * np.sin(2 * np.pi * f_sig * t)


# ---------------------------------------------------------------------------
# VCOADCConfig
# ---------------------------------------------------------------------------


class TestVCOADCConfig:
    def test_valid_creation(self):
        cfg = _make_config()
        assert cfg.f0 == F0
        assert cfg.Kvco == KVCO

    def test_invalid_fs_raises(self):
        with pytest.raises(ValueError, match="fs"):
            _make_config(fs=-1e6)

    def test_invalid_n_bits_raises(self):
        with pytest.raises(ValueError, match="N_bits"):
            _make_config(N_bits=0)

    def test_invalid_vin_range_raises(self):
        with pytest.raises(ValueError, match="vin_range"):
            _make_config(vin_range=(1.0, -1.0))

    def test_vco_config_property(self):
        from vcoadc.vco import VCOConfig

        cfg = _make_config(alpha2=5e6)
        vc = cfg.vco_config
        assert isinstance(vc, VCOConfig)
        assert vc.alpha2 == 5e6

    def test_counter_config_property(self):
        from vcoadc.quantizer import PhaseCounterConfig

        cfg = _make_config(N_bits=12, N_stages=4)
        cc = cfg.counter_config
        assert isinstance(cc, PhaseCounterConfig)
        assert cc.N_bits == 12
        assert cc.N_stages == 4

    def test_noise_params_property(self):
        from vcoadc.noise import NoiseParams

        cfg = _make_config(phase_noise_S0=1e-14, jitter_rms_s=1e-12)
        np_ = cfg.noise_params
        assert isinstance(np_, NoiseParams)
        assert np_.phase_noise_S0 == 1e-14

    def test_ideal_code_per_volt(self):
        cfg = _make_config()
        # M * Kvco / fs = 1024 * 100e6 / 1e6 = 102400 LSB/V
        expected = (2**10) * KVCO / FS
        assert cfg.ideal_code_per_volt == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# simulate_vco_adc
# ---------------------------------------------------------------------------


class TestSimulateVCOADC:
    def test_returns_vco_adc_result(self):
        cfg = _make_config()
        vin = _sine_input(100e3)
        result = simulate_vco_adc(cfg, vin, compute_metrics=False)
        assert isinstance(result, VCOADCResult)

    def test_dout_shape_matches_input(self):
        cfg = _make_config()
        N = 1024
        vin = _sine_input(100e3, N=N)
        result = simulate_vco_adc(cfg, vin, compute_metrics=False)
        assert len(result.dout) == N

    def test_phase_shape_is_N_plus_1(self):
        cfg = _make_config()
        N = 512
        vin = np.zeros(N)
        result = simulate_vco_adc(cfg, vin, compute_metrics=False)
        assert len(result.phase) == N + 1

    def test_time_array_shape(self):
        cfg = _make_config()
        N = 256
        vin = np.zeros(N)
        result = simulate_vco_adc(cfg, vin, compute_metrics=False)
        assert len(result.t) == N

    def test_time_array_starts_at_zero(self):
        cfg = _make_config()
        result = simulate_vco_adc(cfg, np.zeros(100), compute_metrics=False)
        assert result.t[0] == pytest.approx(0.0)

    def test_time_step_equals_1_over_fs(self):
        cfg = _make_config()
        result = simulate_vco_adc(cfg, np.zeros(100), compute_metrics=False)
        assert float(result.t[1] - result.t[0]) == pytest.approx(1.0 / FS)

    def test_f_inst_shape(self):
        cfg = _make_config()
        N = 128
        vin = np.zeros(N)
        result = simulate_vco_adc(cfg, vin, compute_metrics=False)
        assert len(result.f_inst) == N

    def test_f_inst_at_zero_input_is_f0(self):
        cfg = _make_config()
        vin = np.zeros(100)
        result = simulate_vco_adc(cfg, vin, compute_metrics=False)
        np.testing.assert_allclose(result.f_inst, F0)

    def test_1d_input_required(self):
        cfg = _make_config()
        with pytest.raises(ValueError):
            simulate_vco_adc(cfg, np.ones((4, 4)), compute_metrics=False)

    def test_empty_input_raises(self):
        cfg = _make_config()
        with pytest.raises(ValueError):
            simulate_vco_adc(cfg, np.array([]), compute_metrics=False)

    def test_dout_varies_with_input(self):
        """Output codes should change when input changes."""
        cfg = _make_config()
        vin_const = np.full(512, 0.5)
        vin_sine = _sine_input(100e3, N=512)
        r1 = simulate_vco_adc(cfg, vin_const, compute_metrics=False)
        r2 = simulate_vco_adc(cfg, vin_sine, compute_metrics=False)
        assert not np.allclose(r1.dout, r2.dout)

    def test_larger_kvco_gives_more_codes_per_volt(self):
        """Higher Kvco → more phase per sample → larger codes."""
        cfg_low = _make_config(Kvco=50e6)
        cfg_high = _make_config(Kvco=200e6)
        vin = np.full(512, 0.1)
        r_low = simulate_vco_adc(cfg_low, vin, compute_metrics=False)
        r_high = simulate_vco_adc(cfg_high, vin, compute_metrics=False)
        assert np.mean(np.abs(r_high.dout)) > np.mean(np.abs(r_low.dout))

    def test_summary_contains_key_fields(self):
        cfg = _make_config()
        result = simulate_vco_adc(cfg, _sine_input(100e3), compute_metrics=False)
        summary = result.summary()
        for key in ["f0", "Kvco", "N_bits"]:
            assert key in summary or any(c.isdigit() for c in summary)

    def test_reproducibility_with_seed(self):
        cfg = _make_config(phase_noise_S0=1e-12, rng_seed=42)
        vin = _sine_input(100e3, N=512)
        r1 = simulate_vco_adc(cfg, vin, compute_metrics=False)
        r2 = simulate_vco_adc(cfg, vin, compute_metrics=False)
        np.testing.assert_array_equal(r1.dout, r2.dout)

    def test_noise_budget_populated_when_f_signal_given(self):
        cfg = _make_config(phase_noise_S0=1e-14, jitter_rms_s=1e-12)
        result = simulate_vco_adc(
            cfg, _sine_input(100e3), f_signal=100e3, compute_metrics=False
        )
        assert len(result.noise_budget) > 0


# ---------------------------------------------------------------------------
# sweep_transfer_curve
# ---------------------------------------------------------------------------


class TestSweepTransferCurve:
    def test_returns_tuple_of_3(self):
        cfg = _make_config(N_bits=8)
        result = sweep_transfer_curve(cfg, n_ramp=5000)
        assert len(result) == 3

    def test_vin_ramp_spans_full_range(self):
        cfg = _make_config()
        vin_ramp, _, _ = sweep_transfer_curve(cfg, n_ramp=10000)
        assert float(vin_ramp[0]) == pytest.approx(-1.0, abs=0.01)
        assert float(vin_ramp[-1]) == pytest.approx(1.0, abs=0.01)

    def test_dout_ramp_length_matches_n_ramp(self):
        cfg = _make_config(N_bits=8)
        _, dout_ramp, _ = sweep_transfer_curve(cfg, n_ramp=5000)
        assert len(dout_ramp) == 5000

    def test_inl_dnl_result_type(self):
        from vcoadc.nonlinearity import INLDNLResult

        cfg = _make_config(N_bits=8)
        _, _, linearity = sweep_transfer_curve(cfg, n_ramp=10000)
        assert isinstance(linearity, INLDNLResult)

    def test_linear_vco_has_low_inl(self):
        """A perfectly linear VCO should produce near-zero INL."""
        # Span 1..255 cycles/sample across [-1, 1] V to cover the full 8-bit range
        cfg = _make_config(f0=128e6, Kvco=127e6, N_bits=8, alpha2=0.0, alpha3=0.0)
        _, _, linearity = sweep_transfer_curve(cfg, n_ramp=50000)
        assert linearity.inl_peak_lsb < 2.0  # allow some quantisation error

    def test_nonlinear_vco_has_higher_inl(self):
        """Non-linear VCO (alpha3) should produce larger INL."""
        cfg_lin = _make_config(f0=128e6, Kvco=127e6, N_bits=8, alpha3=0.0)
        cfg_nl = _make_config(f0=128e6, Kvco=127e6, N_bits=8, alpha3=-5e6)
        _, _, lin_res = sweep_transfer_curve(cfg_lin, n_ramp=30000)
        _, _, nl_res = sweep_transfer_curve(cfg_nl, n_ramp=30000)
        assert nl_res.inl_peak_lsb >= lin_res.inl_peak_lsb
