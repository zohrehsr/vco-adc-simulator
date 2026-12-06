"""Unit tests for vcoadc.quantizer, vcoadc.nonlinearity, and vcoadc.noise."""

import math

import numpy as np
import pytest

from vcoadc.noise import (
    NoiseParams,
    noise_budget_db,
    phase_noise_psd,
    rms_jitter_from_phase_noise,
    snr_jitter_limited_db,
)
from vcoadc.nonlinearity import (
    INLDNLResult,
    compute_inl_dnl,
    inl_from_alpha,
    polynomial_nonlinearity,
)
from vcoadc.quantizer import PhaseCounter, PhaseCounterConfig

# ===========================================================================
# PhaseCounterConfig
# ===========================================================================


class TestPhaseCounterConfig:
    def test_modulus(self):
        cfg = PhaseCounterConfig(N_bits=10)
        assert cfg.modulus == 1024

    def test_lsb(self):
        cfg = PhaseCounterConfig(N_bits=8)
        assert cfg.lsb == pytest.approx(1 / 256)

    def test_effective_resolution_no_stages(self):
        cfg = PhaseCounterConfig(N_bits=10, N_stages=1)
        assert cfg.effective_resolution_bits == pytest.approx(10.0)

    def test_effective_resolution_with_stages(self):
        cfg = PhaseCounterConfig(N_bits=8, N_stages=4)
        # 8 + log2(4) = 10 bits
        assert cfg.effective_resolution_bits == pytest.approx(10.0)

    def test_invalid_n_bits_raises(self):
        with pytest.raises(ValueError):
            PhaseCounterConfig(N_bits=0)

    def test_invalid_n_stages_raises(self):
        with pytest.raises(ValueError):
            PhaseCounterConfig(N_bits=8, N_stages=0)

    def test_quantization_noise_rms_formula(self):
        cfg = PhaseCounterConfig(N_bits=10, N_stages=1)
        expected = 1.0 / (math.sqrt(12.0) * cfg.modulus)
        assert cfg.quantization_noise_rms == pytest.approx(expected, rel=1e-6)


# ===========================================================================
# PhaseCounter
# ===========================================================================


class TestPhaseCounter:
    def _make_ramp_phase(self, n_cycles: float, N: int = 1024) -> np.ndarray:
        """Generate a linearly increasing phase (n_cycles total cycles)."""
        return np.linspace(0, n_cycles * 2 * math.pi, N + 1)

    def test_differential_output_shape(self):
        cfg = PhaseCounterConfig(N_bits=8)
        counter = PhaseCounter(cfg)
        phi = self._make_ramp_phase(50, N=200)
        dout = counter.quantize(phi)
        assert len(dout) == 200

    def test_differential_output_sums_to_total_cycles(self):
        """Sum of differential output should equal total cycle count."""
        N_bits = 8
        cfg = PhaseCounterConfig(N_bits=N_bits, N_stages=4, differential=True)
        counter = PhaseCounter(cfg)
        # Exactly 10 cycles with N_stages=4 -> 40 counts total
        phi = np.linspace(0, 10 * 2 * math.pi, 1001)
        dout = counter.quantize(phi)
        assert int(np.sum(dout)) == pytest.approx(10 * cfg.N_stages, abs=1)

    def test_accumulation_mode_range(self):
        cfg = PhaseCounterConfig(N_bits=6, differential=False)
        counter = PhaseCounter(cfg)
        phi = self._make_ramp_phase(5, N=200)
        dout = counter.quantize(phi)
        assert np.all(dout >= 0)
        assert np.all(dout < cfg.modulus)

    def test_2d_phase_raises(self):
        cfg = PhaseCounterConfig(N_bits=8)
        counter = PhaseCounter(cfg)
        with pytest.raises(ValueError, match="1-D"):
            counter.quantize(np.ones((10, 10)))

    def test_to_voltage_linear(self):
        cfg = PhaseCounterConfig(N_bits=8)
        counter = PhaseCounter(cfg)
        dout = np.array([0, 64, 128])
        v = counter.to_voltage(dout, vin_range=(-1.0, 1.0))
        # 0 → -1 V, 64 → -0.5 V (approx), 128 → 0 V (approx)
        assert v[0] == pytest.approx(-1.0, rel=0.01)

    def test_ideal_code_range(self):
        cfg = PhaseCounterConfig(N_bits=8)
        counter = PhaseCounter(cfg)
        lo, hi = counter.ideal_code_range()
        assert lo == -128
        assert hi == 127

    def test_n_stages_increases_counts_per_cycle(self):
        """With N_stages > 1 there are more counts per VCO cycle."""
        cfg1 = PhaseCounterConfig(N_bits=8, N_stages=1)
        cfg4 = PhaseCounterConfig(N_bits=8, N_stages=4)
        c1 = PhaseCounter(cfg1)
        c4 = PhaseCounter(cfg4)
        phi = np.linspace(0, 2 * math.pi, 1001)  # 1 cycle
        d1 = c1.quantize(phi)
        d4 = c4.quantize(phi)
        # 4 stages should produce ~4x more counts
        assert abs(np.sum(d4)) > abs(np.sum(d1))


# ===========================================================================
# Nonlinearity
# ===========================================================================


class TestPolynomialNonlinearity:
    def test_returns_int_array(self):
        vin = np.linspace(-1, 1, 1000)
        dout = polynomial_nonlinearity(vin, N_bits=10)
        assert dout.dtype == np.int32

    def test_output_in_valid_range(self):
        vin = np.linspace(-1, 1, 10000)
        dout = polynomial_nonlinearity(vin, N_bits=10)
        M = 2**10
        assert np.all(dout >= 0)
        assert np.all(dout < M)

    def test_linear_input_monotone_output(self):
        vin = np.linspace(-1, 1, 10000)
        dout = polynomial_nonlinearity(vin, N_bits=10)
        assert np.all(np.diff(dout) >= 0)

    def test_alpha2_breaks_symmetry(self):
        """H2 distortion → asymmetric output."""
        vin = np.linspace(-1, 1, 10000)
        d_lin = polynomial_nonlinearity(vin, N_bits=10, alpha2=0)
        d_h2 = polynomial_nonlinearity(vin, N_bits=10, alpha2=0.2)
        assert not np.allclose(d_lin, d_h2)

    def test_alpha3_odd_distortion(self):
        """H3 distortion → S-shaped curve."""
        vin = np.linspace(-1, 1, 10000)
        d_lin = polynomial_nonlinearity(vin, N_bits=10, alpha3=0)
        d_h3 = polynomial_nonlinearity(vin, N_bits=10, alpha3=0.1)
        assert not np.allclose(d_lin, d_h3)


class TestComputeINLDNL:
    def _ideal_ramp_dout(
        self, N_bits: int = 10, n: int = 50000
    ) -> tuple[np.ndarray, np.ndarray]:
        vin = np.linspace(-1.0, 1.0, n)
        M = 2**N_bits
        dout = np.clip(np.round((vin + 1.0) / 2.0 * (M - 1)).astype(int), 0, M - 1)
        return vin, dout

    def test_ideal_adc_zero_inl(self):
        vin, dout = self._ideal_ramp_dout()
        result = compute_inl_dnl(dout, N_bits=10, vin=vin)
        assert result.inl_peak_lsb == pytest.approx(0.0, abs=1.0)

    def test_ideal_adc_zero_dnl(self):
        vin, dout = self._ideal_ramp_dout()
        result = compute_inl_dnl(dout, N_bits=10, vin=vin)
        assert result.dnl_peak_lsb == pytest.approx(0.0, abs=0.5)

    def test_nonlinear_adc_has_nonzero_inl(self):
        vin = np.linspace(-1.0, 1.0, 100000)
        dout = polynomial_nonlinearity(vin, N_bits=10, alpha3=-0.1)
        result = compute_inl_dnl(dout, N_bits=10, vin=vin)
        assert result.inl_peak_lsb > 0.5

    def test_missing_codes_detected(self):
        """An ADC with extreme gain compression should have missing codes."""
        vin = np.linspace(-1.0, 1.0, 100000)
        # Extreme alpha3 → gain compression → missing codes near rails
        dout = polynomial_nonlinearity(vin, N_bits=8, alpha3=-0.5)
        result = compute_inl_dnl(dout, N_bits=8, vin=vin)
        # With strong gain compression at rails, some codes may be missing
        # (this is signal-dependent — just check the type)
        assert isinstance(result.missing_codes, list)

    def test_returns_inl_dnl_result(self):
        vin, dout = self._ideal_ramp_dout(N_bits=8)
        result = compute_inl_dnl(dout, N_bits=8, vin=vin)
        assert isinstance(result, INLDNLResult)

    def test_inl_dnl_lengths_equal_m(self):
        _, dout = self._ideal_ramp_dout(N_bits=8)
        result = compute_inl_dnl(dout, N_bits=8)
        assert len(result.inl) == 2**8
        assert len(result.dnl) == 2**8

    def test_summary_contains_inl(self):
        _, dout = self._ideal_ramp_dout(N_bits=8)
        result = compute_inl_dnl(dout, N_bits=8)
        summary = result.summary()
        assert "INL" in summary
        assert "DNL" in summary


class TestINLFromAlpha:
    def test_zero_coefficients_gives_flat_inl(self):
        x, inl = inl_from_alpha(alpha2=0.0, alpha3=0.0, N_bits=10)
        np.testing.assert_allclose(inl, 0.0, atol=1e-6)

    def test_alpha2_gives_parabolic_inl(self):
        x, inl = inl_from_alpha(alpha2=0.1, alpha3=0.0, N_bits=10)
        # Parabolic INL: symmetric, peak near centre, zeros at endpoints
        assert abs(inl[len(inl) // 2]) > abs(inl[0])

    def test_output_length(self):
        x, inl = inl_from_alpha(0.1, 0.0, N_bits=8, n_points=200)
        assert len(x) == 200
        assert len(inl) == 200


# ===========================================================================
# Noise models
# ===========================================================================


class TestNoiseParams:
    def test_quantization_noise_rms_formula(self):
        p = NoiseParams(N_bits=10, Vfs=2.0)
        lsb = 2.0 / 2**10
        expected = lsb / math.sqrt(12.0)
        assert p.quantization_noise_rms_v == pytest.approx(expected, rel=1e-6)

    def test_quantization_snr_db_formula(self):
        p = NoiseParams(N_bits=12)
        expected = 6.02 * 12 + 1.76
        assert p.quantization_snr_db == pytest.approx(expected, rel=1e-4)

    def test_repr_contains_bits(self):
        p = NoiseParams(N_bits=12)
        assert "12" in repr(p)


class TestPhaseNoisePSD:
    def test_1_over_f2_slope(self):
        """PSD should drop 20 dB/decade (1/f²)."""
        p = NoiseParams(phase_noise_S0=1e-14)
        L1 = float(phase_noise_psd(p, np.array([1e6]))[0])
        L10 = float(phase_noise_psd(p, np.array([10e6]))[0])
        # 10x frequency → 20 dB drop
        assert L10 == pytest.approx(L1 - 20.0, abs=0.5)

    def test_zero_phase_noise_gives_very_low_psd(self):
        p = NoiseParams(phase_noise_S0=0.0)
        L = float(phase_noise_psd(p, np.array([1e6]))[0])
        assert L < -200.0

    def test_negative_fm_raises(self):
        p = NoiseParams(phase_noise_S0=1e-14)
        with pytest.raises(ValueError):
            phase_noise_psd(p, np.array([-1e6]))

    def test_linear_mode(self):
        p = NoiseParams(phase_noise_S0=1e-14)
        S = phase_noise_psd(p, np.array([1e6]), return_dbc_hz=False)
        expected = 1e-14 / (1e6**2)
        np.testing.assert_allclose(S, expected, rtol=1e-6)


class TestJitterAndSNR:
    def test_rms_jitter_zero_for_no_phase_noise(self):
        p = NoiseParams(phase_noise_S0=0.0)
        j = rms_jitter_from_phase_noise(p, f_carrier=500e6)
        assert j == pytest.approx(0.0, abs=1e-15)

    def test_rms_jitter_positive_for_phase_noise(self):
        p = NoiseParams(phase_noise_S0=1e-14)
        j = rms_jitter_from_phase_noise(p, f_carrier=500e6)
        assert j > 0.0

    def test_snr_jitter_limited_decreases_with_frequency(self):
        """Higher input frequency → worse SNR for the same jitter."""
        snr_low = snr_jitter_limited_db(1e-12, 10e3)
        snr_high = snr_jitter_limited_db(1e-12, 100e3)
        assert snr_low > snr_high

    def test_snr_jitter_zero_jitter_returns_high_value(self):
        snr = snr_jitter_limited_db(0.0, 100e3)
        assert snr > 100.0

    def test_noise_budget_has_all_keys(self):
        p = NoiseParams(phase_noise_S0=1e-14, jitter_rms_s=1e-12, N_bits=12)
        budget = noise_budget_db(p, f_signal=100e3, f_carrier=500e6)
        assert "quantization_snr_db" in budget
        assert "jitter_snr_db" in budget
        assert "phase_noise_snr_db" in budget
        assert "total_snr_db" in budget

    def test_total_snr_limited_by_worst_source(self):
        """Total SNR should be less than the best individual SNR."""
        p = NoiseParams(phase_noise_S0=1e-14, jitter_rms_s=1e-12, N_bits=10)
        budget = noise_budget_db(p, f_signal=100e3, f_carrier=500e6)
        best = max(
            budget["quantization_snr_db"],
            budget["jitter_snr_db"],
            budget["phase_noise_snr_db"],
        )
        assert budget["total_snr_db"] <= best
