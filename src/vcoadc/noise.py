"""Noise models: phase noise PSD, jitter, and thermal noise.

This module implements the dominant noise sources in a VCO-based ADC:

1. **VCO phase noise** (1/f² region, ring oscillator model)
   - Modelled as a Wiener process (cumulative white frequency noise)
   - PSD: S_φ(f) = S0 / f²  [rad²/Hz]

2. **Aperture jitter** (sampling clock uncertainty)
   - Gaussian timing error σ_t → amplitude noise σ_v = A·(2πf·σ_t)
   - Equivalent SNR degradation: SNR_jitter = −20·log10(2π·f·σ_t)

3. **Thermal / quantisation noise floor**
   - Quantisation noise: σ²_q = Δ²/12  where Δ = Vfs / 2^N

Reference
---------
* B. Razavi, "A Study of Phase Noise in CMOS Oscillators," JSSC 1996.
* M. Steyaert et al., "VCO-Based Analog-to-Digital Conversion," CICC 2010.
* B. Murmann, "ADC Performance Survey 1997–2024," Stanford.

Usage
-----
>>> from vcoadc.noise import NoiseParams, phase_noise_psd, rms_jitter_from_phase_noise
>>> params = NoiseParams(
...     phase_noise_S0=1e-14,   # 1/f² coefficient
...     jitter_rms_s=1e-12,     # 1 ps RMS clock jitter
...     N_bits=12,
...     Vfs=2.0,
... )
>>> import numpy as np
>>> fm = np.logspace(3, 8, 500)   # 1 kHz – 100 MHz offset
>>> psd_db = phase_noise_psd(params, fm)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class NoiseParams:
    """Aggregated noise parameters for a VCO-ADC.

    Attributes:
        phase_noise_S0:  1/f² phase noise coefficient [rad²·Hz].
                         Single-sideband PSD: L(fm) = S0 / (2 * fm²)  [dBc/Hz].
                         Typical ring oscillator: 1e-14 to 1e-10.
        jitter_rms_s:    RMS aperture jitter of the sampling clock [s].
                         Typical: 100 fs to 10 ps.
        N_bits:          ADC resolution [bits].  Used for quantisation noise.
        Vfs:             Full-scale input range (peak-to-peak) [V].
        thermal_kT:      Thermal noise power kT at 300 K [J].
                         Defaults to kT = 4.14e-21 J (k=1.38e-23, T=300).
        noise_figure_db: Amplifier / input buffer noise figure [dB].
                         0 dB = ideal (noiseless) input stage.
    """

    phase_noise_S0: float = 0.0
    jitter_rms_s: float = 0.0
    N_bits: int = 10
    Vfs: float = 2.0
    thermal_kT: float = 4.14e-21
    noise_figure_db: float = 0.0

    @property
    def quantization_noise_rms_v(self) -> float:
        """RMS quantisation noise voltage [V].

        σ_q = (Vfs / 2^N) / sqrt(12)
        """
        lsb = self.Vfs / (2**self.N_bits)
        return lsb / math.sqrt(12.0)

    @property
    def quantization_snr_db(self) -> float:
        """Ideal quantisation SNR for a full-scale sine [dB].

        SNR_q = 6.02 * N + 1.76  [dB]
        """
        return 6.02 * self.N_bits + 1.76

    def __repr__(self) -> str:
        return (
            f"NoiseParams(S0={self.phase_noise_S0:.2g} rad²·Hz, "
            f"jitter={self.jitter_rms_s * 1e12:.2f} ps, "
            f"N_bits={self.N_bits}, Vfs={self.Vfs} V)"
        )


# ---------------------------------------------------------------------------
# Phase noise PSD
# ---------------------------------------------------------------------------


def phase_noise_psd(
    params: NoiseParams,
    fm: np.ndarray,
    return_dbc_hz: bool = True,
) -> np.ndarray:
    """Compute the single-sideband VCO phase noise PSD.

    Uses the simplified 1/f² (white frequency noise) model:

        S_φ(fm) = S0 / fm²          [rad²/Hz]
        L(fm)   = 10 · log10( S0 / (2 · fm²) )  [dBc/Hz]

    Args:
        params:        :class:`NoiseParams` with phase noise S0.
        fm:            Offset frequency array [Hz].  Must be > 0.
        return_dbc_hz: If ``True`` (default), return L(fm) in dBc/Hz.
                       If ``False``, return S_φ(fm) in rad²/Hz (linear).

    Returns:
        Phase noise array, same shape as *fm*.

    Raises:
        ValueError: If any element of *fm* <= 0.

    Example:
        >>> import numpy as np
        >>> from vcoadc.noise import NoiseParams, phase_noise_psd
        >>> p = NoiseParams(phase_noise_S0=1e-14)
        >>> fm = np.logspace(3, 8, 500)
        >>> L_dbc = phase_noise_psd(p, fm)
        >>> print(f"L(1 MHz) = {np.interp(1e6, fm, L_dbc):.1f} dBc/Hz")
    """
    fm = np.asarray(fm, dtype=float)
    if np.any(fm <= 0):
        raise ValueError("All offset frequencies fm must be > 0.")

    S_phi = params.phase_noise_S0 / (fm**2)  # [rad²/Hz]

    if return_dbc_hz:
        # SSB phase noise L(fm) = S_φ(fm) / 2  → dBc/Hz
        L = 10.0 * np.log10(np.where(S_phi > 0, S_phi / 2.0, 1e-30))
        return L
    return S_phi


def integrated_phase_noise(
    params: NoiseParams,
    fm_min: float,
    fm_max: float,
) -> float:
    """Integrate phase noise power over a frequency band [fm_min, fm_max].

    For 1/f² noise: ∫_{f1}^{f2} S0/f² df = S0 * (1/f1 − 1/f2)

    Args:
        params:  :class:`NoiseParams`.
        fm_min:  Lower integration bound [Hz].
        fm_max:  Upper integration bound [Hz].

    Returns:
        Integrated phase noise power [rad²].
    """
    if params.phase_noise_S0 <= 0:
        return 0.0
    return params.phase_noise_S0 * (1.0 / fm_min - 1.0 / fm_max)


def rms_phase_noise_rad(
    params: NoiseParams,
    fm_min: float = 1e3,
    fm_max: float = 1e9,
) -> float:
    """Return RMS phase noise [rad] integrated over [fm_min, fm_max].

    Args:
        params:  :class:`NoiseParams`.
        fm_min:  Lower bound [Hz].  Default 1 kHz.
        fm_max:  Upper bound [Hz].  Default 1 GHz.

    Returns:
        RMS phase noise in radians.
    """
    return math.sqrt(integrated_phase_noise(params, fm_min, fm_max))


# ---------------------------------------------------------------------------
# Jitter
# ---------------------------------------------------------------------------


def rms_jitter_from_phase_noise(
    params: NoiseParams,
    f_carrier: float,
    fm_min: float = 1e3,
    fm_max: float = 1e9,
) -> float:
    """Convert integrated phase noise to RMS timing jitter.

    The relationship between RMS phase noise and timing jitter is:

        σ_t = σ_φ / (2π * f_carrier)

    Args:
        params:     :class:`NoiseParams`.
        f_carrier:  VCO carrier (centre) frequency [Hz].
        fm_min:     Lower integration limit [Hz].
        fm_max:     Upper integration limit [Hz].

    Returns:
        RMS timing jitter [s].

    Example:
        >>> from vcoadc.noise import NoiseParams, rms_jitter_from_phase_noise
        >>> p = NoiseParams(phase_noise_S0=1e-14)
        >>> jitter = rms_jitter_from_phase_noise(p, f_carrier=500e6)
        >>> print(f"RMS jitter = {jitter*1e12:.2f} ps")
    """
    sigma_phi = rms_phase_noise_rad(params, fm_min, fm_max)
    return sigma_phi / (2.0 * math.pi * f_carrier)


def snr_jitter_limited_db(
    jitter_rms_s: float,
    f_signal: float,
) -> float:
    """SNR limit imposed by aperture jitter for a sinusoidal input.

    For a full-scale sinewave A·sin(2πf·t), aperture jitter σ_t causes
    an amplitude error:

        σ_v = A · 2πf · σ_t

    Leading to an SNR limit:

        SNR_jitter = −20 · log10(2π · f · σ_t)   [dB]

    Args:
        jitter_rms_s: RMS aperture jitter [s].
        f_signal:     Input signal frequency [Hz].

    Returns:
        Jitter-limited SNR [dB].  Positive value = signal > noise.

    Example:
        >>> snr = snr_jitter_limited_db(jitter_rms_s=1e-12, f_signal=100e3)
        >>> print(f"Jitter SNR limit @ 100 kHz: {snr:.1f} dB")
    """
    if jitter_rms_s <= 0 or f_signal <= 0:
        return 200.0  # effectively no jitter limit
    return -20.0 * math.log10(2.0 * math.pi * f_signal * jitter_rms_s)


# ---------------------------------------------------------------------------
# Total noise budget
# ---------------------------------------------------------------------------


def noise_budget_db(
    params: NoiseParams,
    f_signal: float,
    f_carrier: float,
    fm_min: float = 1e3,
) -> dict[str, float]:
    """Return a breakdown of all noise contributions in dB (SNR per source).

    Args:
        params:     :class:`NoiseParams`.
        f_signal:   Input signal frequency [Hz].
        f_carrier:  VCO carrier frequency [Hz].
        fm_min:     Lower phase noise integration bound [Hz].

    Returns:
        Dict with keys:
        ``"quantization_snr_db"``, ``"jitter_snr_db"``,
        ``"phase_noise_snr_db"``, ``"total_snr_db"``
    """
    # Quantisation
    q_snr = params.quantization_snr_db

    # Clock jitter (input + internal)
    j_snr = snr_jitter_limited_db(params.jitter_rms_s, f_signal)

    # Phase noise → jitter → SNR
    sigma_t_pn = rms_jitter_from_phase_noise(params, f_carrier, fm_min=fm_min)
    pn_snr = snr_jitter_limited_db(sigma_t_pn, f_signal)

    # Total: sum noise powers (inverse SNR sum)
    snr_linear = [10 ** (s / 10) for s in [q_snr, j_snr, pn_snr]]
    noise_total = sum(1.0 / max(s, 1e-30) for s in snr_linear)
    total_snr = 10.0 * math.log10(1.0 / max(noise_total, 1e-30))

    return {
        "quantization_snr_db": q_snr,
        "jitter_snr_db": j_snr,
        "phase_noise_snr_db": pn_snr,
        "total_snr_db": total_snr,
    }
