"""VCO behavioral model: tuning curve, phase accumulation, and non-linearity.

Operating principle
-------------------
A Voltage-Controlled Oscillator (VCO) converts an input control voltage Vc
into an instantaneous output frequency:

    f(Vc) = f0 + Kvco * Vc                           (ideal, linear)
    f(Vc) = f0 + Kvco * Vc + α2*Vc² + α3*Vc³ + ...  (with non-linearity)

In a VCO-based ADC, the **accumulated phase** over a fixed conversion window
Tconv encodes the input voltage:

    φ[n] = 2π * ∫_{0}^{Tconv} f(Vc(t)) dt

The digital output is proportional to the **phase difference** between
consecutive conversion windows (first-order ΔΣ-like differentiation),
which removes accumulated DC phase offset and makes the architecture
inherently first-order noise-shaping.

Non-linearity sources
---------------------
* **Tuning curve curvature**: Kvco = df/dVc is not constant → harmonic
  distortion at H2 (α2 term) and H3 (α3 term).
* **Frequency clamping**: VCO cannot oscillate below 0 Hz or above its
  maximum ring frequency → hard clipping at the rail.
* **Temperature / process variation**: f0 and Kvco drift (not modelled here).

Phase noise (Leeson's model)
----------------------------
Single-sideband phase noise [dBc/Hz]:

    L(fm) = 10 log10 { (f0 / (2*Q*fm))² * (1 + fc/fm) * FkT/(2*Ps) + Δθ²/2 }

Simplified form used here (ring oscillator, Q ≈ 0.5):

    S_φ(fm) = S0 / fm²     [rad²/Hz]   (1/f² region only)

where S0 = (f0 * Kvco_noise)² sets the noise floor.

Usage
-----
>>> from vcoadc.vco import VCOConfig, VCOTuningCurve, simulate_vco_phase
>>> import numpy as np
>>> cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=5e6, alpha3=-2e6)
>>> curve = VCOTuningCurve(cfg, vin_range=(-1.0, 1.0), n_points=201)
>>> print(f"Kvco at 0 V  : {curve.kvco_at(0.0):.3g} Hz/V")
>>> print(f"Kvco at 0.8 V: {curve.kvco_at(0.8):.3g} Hz/V")
>>> t = np.arange(1024) / 1e6
>>> vin = 0.3 * np.ones(1024)
>>> phi = simulate_vco_phase(cfg, vin, fs=1e6)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class VCOConfig:
    """VCO behavioral model configuration.

    Attributes:
        f0:        Free-running frequency [Hz] at Vc = 0.
        Kvco:      Linear tuning gain [Hz/V].
        alpha2:    Second-order tuning non-linearity coefficient [Hz/V²].
                   Models the dominant even-order distortion (H2).
        alpha3:    Third-order tuning non-linearity coefficient [Hz/V³].
                   Models the dominant odd-order distortion (H3).
        f_min:     Minimum oscillation frequency (clamping) [Hz].
                   Defaults to 0 (physical lower bound).
        f_max:     Maximum oscillation frequency (clamping) [Hz].
                   Defaults to 10 * f0.
        phase_noise_S0: Phase noise power spectral density at 1 Hz offset
                   [rad²·Hz], used in the 1/f² noise model.
                   Set to 0 to disable phase noise.
        n_stages:  Number of inverter stages in a ring oscillator model.
                   Used for multi-phase output simulation.  Set to 1 for
                   single-phase / LC VCO models.
    """

    f0: float
    Kvco: float
    alpha2: float = 0.0
    alpha3: float = 0.0
    f_min: float = 0.0
    f_max: Optional[float] = None
    phase_noise_S0: float = 0.0
    n_stages: int = 1

    def __post_init__(self) -> None:
        if self.f0 <= 0:
            raise ValueError(f"f0 must be positive, got {self.f0}")
        if self.Kvco <= 0:
            raise ValueError(f"Kvco must be positive, got {self.Kvco}")
        if self.f_max is None:
            object.__setattr__(self, "f_max", 10.0 * self.f0)
        if self.f_min < 0:
            raise ValueError("f_min must be >= 0")

    def frequency(self, vc: float | np.ndarray) -> float | np.ndarray:
        """Compute instantaneous VCO frequency for a given control voltage.

        Uses the polynomial tuning model:

            f(Vc) = f0 + Kvco*Vc + α2*Vc² + α3*Vc³

        and clamps to [f_min, f_max].

        Args:
            vc: Control voltage [V].  Scalar or numpy array.

        Returns:
            Instantaneous frequency [Hz], same shape as *vc*.
        """
        f = self.f0 + self.Kvco * vc + self.alpha2 * vc**2 + self.alpha3 * vc**3
        return (
            float(np.clip(f, self.f_min, self.f_max))
            if np.isscalar(vc)
            else np.clip(f, self.f_min, self.f_max)
        )

    def kvco_local(self, vc: float) -> float:
        """Local (small-signal) tuning gain df/dVc at a given bias point.

        Args:
            vc: Bias voltage [V].

        Returns:
            Local Kvco [Hz/V].
        """
        return self.Kvco + 2.0 * self.alpha2 * vc + 3.0 * self.alpha3 * vc**2

    def vin_range_linear(self, linearity_pct: float = 1.0) -> tuple[float, float]:
        """Estimate the input voltage range where the tuning is 'linear'.

        Returns the range [−Vlim, +Vlim] where the local Kvco deviates from
        the nominal Kvco by less than *linearity_pct* percent.

        Args:
            linearity_pct: Maximum allowed Kvco deviation [%].

        Returns:
            Tuple (v_min, v_max) in volts.
        """
        tol = linearity_pct / 100.0
        v_lim = abs(self.Kvco * tol / (2.0 * abs(self.alpha2) + 1e-30))
        v_lim = min(v_lim, abs(self.Kvco) / (3.0 * abs(self.alpha3) + 1e-30))
        return -v_lim, v_lim

    def __repr__(self) -> str:
        return (
            f"VCOConfig(f0={self.f0:.3g} Hz, Kvco={self.Kvco:.3g} Hz/V, "
            f"α2={self.alpha2:.2g} Hz/V², α3={self.alpha3:.2g} Hz/V³, "
            f"n_stages={self.n_stages})"
        )


# ---------------------------------------------------------------------------
# Tuning Curve
# ---------------------------------------------------------------------------


@dataclass
class VCOTuningCurve:
    """Pre-computed VCO tuning curve: f(Vc) over a voltage range.

    Useful for plotting and for checking the linearity of the tuning
    characteristic before running a full time-domain simulation.

    Attributes:
        config:     The :class:`VCOConfig` used to generate this curve.
        voltages:   Control voltage sweep array [V].
        frequencies: Corresponding instantaneous frequencies [Hz].
        kvco_local: Local Kvco = df/dVc at each voltage point [Hz/V].
        inl_hz:     Integral non-linearity relative to the best-fit line [Hz].
                    Analogous to ADC INL but in the frequency domain.
    """

    config: VCOConfig
    voltages: np.ndarray
    frequencies: np.ndarray
    kvco_local: np.ndarray
    inl_hz: np.ndarray

    @classmethod
    def compute(
        cls,
        config: VCOConfig,
        vin_range: tuple[float, float] = (-1.0, 1.0),
        n_points: int = 201,
    ) -> "VCOTuningCurve":
        """Compute the tuning curve for the given config and voltage range.

        Args:
            config:    :class:`VCOConfig` instance.
            vin_range: (v_min, v_max) in volts.
            n_points:  Number of sweep points.

        Returns:
            :class:`VCOTuningCurve` instance.

        Example:
            >>> cfg = VCOConfig(f0=500e6, Kvco=100e6, alpha2=8e6)
            >>> curve = VCOTuningCurve.compute(cfg, vin_range=(-1.0, 1.0))
        """
        voltages = np.linspace(vin_range[0], vin_range[1], n_points)
        freqs = config.frequency(voltages)

        # Local Kvco via finite difference
        dv = voltages[1] - voltages[0]
        kvco_loc = np.gradient(freqs, dv)

        # INL in Hz: deviation from best-fit straight line (endpoint fit)
        slope = (freqs[-1] - freqs[0]) / (voltages[-1] - voltages[0])
        intercept = freqs[0] - slope * voltages[0]
        ideal_line = slope * voltages + intercept
        inl_hz = freqs - ideal_line

        return cls(
            config=config,
            voltages=voltages,
            frequencies=freqs,
            kvco_local=kvco_loc,
            inl_hz=inl_hz,
        )

    def kvco_at(self, vc: float) -> float:
        """Interpolate the local Kvco at a given control voltage.

        Args:
            vc: Control voltage [V].

        Returns:
            Interpolated local Kvco [Hz/V].
        """
        return float(np.interp(vc, self.voltages, self.kvco_local))

    def inl_hz_max(self) -> float:
        """Return the peak INL (max absolute deviation from ideal line) [Hz]."""
        return float(np.max(np.abs(self.inl_hz)))

    def inl_pct(self) -> float:
        """Return peak INL as a percentage of the full frequency span."""
        span = float(self.frequencies[-1] - self.frequencies[0])
        return 100.0 * self.inl_hz_max() / max(span, 1e-30)

    def __repr__(self) -> str:
        v0, v1 = float(self.voltages[0]), float(self.voltages[-1])
        f0, f1 = float(self.frequencies[0]), float(self.frequencies[-1])
        return (
            f"VCOTuningCurve(Vc=[{v0:.2f},{v1:.2f}] V, "
            f"f=[{f0 / 1e6:.2f},{f1 / 1e6:.2f}] MHz, "
            f"INL_peak={self.inl_hz_max() / 1e3:.2f} kHz = {self.inl_pct():.2f}%)"
        )


# ---------------------------------------------------------------------------
# VCO State
# ---------------------------------------------------------------------------


@dataclass
class VCOState:
    """Mutable state of a running VCO simulation.

    Attributes:
        phase_rad:  Current accumulated phase [rad].
        time_s:     Current simulation time [s].
        sample_idx: Current sample index.
    """

    phase_rad: float = 0.0
    time_s: float = 0.0
    sample_idx: int = 0

    def reset(self) -> None:
        """Reset state to initial conditions."""
        self.phase_rad = 0.0
        self.time_s = 0.0
        self.sample_idx = 0


# ---------------------------------------------------------------------------
# Phase simulation
# ---------------------------------------------------------------------------


def simulate_vco_phase(
    config: VCOConfig,
    vin: np.ndarray,
    fs: float,
    add_phase_noise: bool = True,
    rng: Optional[np.random.Generator] = None,
    initial_phase: float = 0.0,
) -> np.ndarray:
    """Simulate VCO phase accumulation for a time-varying input voltage.

    For each sample k, the instantaneous frequency f(vin[k]) is computed
    from the polynomial tuning model, and the phase is integrated using
    the rectangular (Euler) rule:

        φ[k+1] = φ[k] + 2π * f(vin[k]) / fs

    Phase noise is added as cumulative Wiener process noise with variance
    matching the 1/f² noise model defined by :attr:`VCOConfig.phase_noise_S0`.

    Args:
        config:          :class:`VCOConfig` with VCO parameters.
        vin:             Input voltage array [V], length N.
        fs:              Sampling frequency (= 1/Ts) [Hz].
        add_phase_noise: Whether to add stochastic phase noise.
        rng:             NumPy random generator for reproducibility.
                         If ``None``, uses the default global generator.
        initial_phase:   Starting phase [rad].  Default 0.

    Returns:
        1-D numpy array of length N+1 containing the accumulated phase [rad]
        at each sample boundary (φ[0] = initial_phase, φ[N] = final phase).

    Example:
        >>> import numpy as np
        >>> from vcoadc.vco import VCOConfig, simulate_vco_phase
        >>> cfg = VCOConfig(f0=500e6, Kvco=100e6, phase_noise_S0=1e-14)
        >>> vin = 0.5 * np.sin(2 * np.pi * 100e3 * np.arange(1024) / 1e6)
        >>> phi = simulate_vco_phase(cfg, vin, fs=1e6)
        >>> print(phi.shape)  # (1025,)
    """
    vin = np.asarray(vin, dtype=float)
    if vin.ndim != 1:
        raise ValueError(f"vin must be 1-D, got shape {vin.shape}")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    N = len(vin)
    dt = 1.0 / fs
    rng = rng or np.random.default_rng()

    # Instantaneous frequency at each sample
    f_inst = config.frequency(vin)  # shape (N,)

    # Phase increments: Δφ[k] = 2π * f[k] * dt
    delta_phi = 2.0 * math.pi * f_inst * dt  # shape (N,)

    # Phase noise: white frequency noise → phase noise follows random walk
    # Variance of phase increment per sample: σ²_Δφ = S0 * (2π)² * dt²  (1/f² model)
    if add_phase_noise and config.phase_noise_S0 > 0:
        # Phase noise std per sample in rad
        sigma_phi = math.sqrt(config.phase_noise_S0) * 2.0 * math.pi * dt
        noise = rng.normal(0.0, sigma_phi, N)
        delta_phi = delta_phi + noise

    # Cumulative sum to get phase
    phase = np.empty(N + 1)
    phase[0] = initial_phase
    phase[1:] = initial_phase + np.cumsum(delta_phi)

    return phase
