"""Top-level VCO-ADC open-loop behavioral simulator.

Architecture overview
---------------------
An **open-loop VCO-ADC** directly connects the control voltage to the VCO
input without a feedback loop.  Conversion steps per sample:

    1. VCO generates a frequency f(Vc) proportional to the input voltage.
    2. A phase counter counts VCO transitions over the conversion window Tconv.
    3. The differential counter output D[n] = C[n] − C[n-1] is the ADC output.

The open-loop architecture has two key non-ideal properties:
* **Tuning non-linearity**: because Kvco = df/dVc is not constant, the
  output is a non-linear function of Vin → INL / THD.
* **First-order noise shaping**: the differentiation (C[n] − C[n-1])
  high-pass filters quantisation noise by (1 − z^{−1}), giving a 20 dB/dec
  noise rise above the signal band — identical to a first-order ΔΣ modulator.

Simulation flow
---------------
    vin[n]
      │
      ▼  VCOConfig.frequency()
    f_inst[n]  (instantaneous frequency incl. non-linearity + phase noise)
      │
      ▼  simulate_vco_phase()
    phase[n]   (accumulated VCO phase in radians)
      │
      ▼  PhaseCounter.quantize()
    dout[n]    (differential digital code, N_bits resolution)

Usage
-----
>>> from vcoadc import VCOADCConfig, simulate_vco_adc, sweep_transfer_curve
>>> import numpy as np
>>> cfg = VCOADCConfig(
...     f0=500e6,
...     Kvco=100e6,
...     fs=1e6,
...     N_bits=10,
...     vin_range=(-1.0, 1.0),
...     alpha2=5e6,          # 5% tuning non-linearity
...     phase_noise_S0=1e-14,
... )
>>> result = simulate_vco_adc(cfg, vin=0.3 * np.sin(2 * np.pi * 100e3 / 1e6 * np.arange(4096)))
>>> print(result)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .noise import NoiseParams, noise_budget_db
from .nonlinearity import INLDNLResult, compute_inl_dnl
from .quantizer import PhaseCounter, PhaseCounterConfig
from .vco import VCOConfig, simulate_vco_phase

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class VCOADCConfig:
    """Full configuration for an open-loop VCO-ADC behavioral simulation.

    Attributes:
        f0:              VCO free-running frequency [Hz].
        Kvco:            VCO tuning gain [Hz/V].
        fs:              ADC sampling rate [Hz].
        N_bits:          Target resolution [bits].
        vin_range:       (v_min, v_max) full-scale input voltage [V].
        N_stages:        Ring-oscillator stages (increases resolution).
        alpha2:          Tuning non-linearity H2 coefficient [Hz/V²].
        alpha3:          Tuning non-linearity H3 coefficient [Hz/V³].
        phase_noise_S0:  VCO 1/f² phase noise coefficient [rad²·Hz].
        jitter_rms_s:    Sampling clock aperture jitter [s].
        add_phase_noise: Enable/disable phase noise simulation.
        rng_seed:        Random seed for reproducibility.  ``None`` = random.
    """

    f0: float
    Kvco: float
    fs: float
    N_bits: int
    vin_range: tuple[float, float] = (-1.0, 1.0)
    N_stages: int = 1
    alpha2: float = 0.0
    alpha3: float = 0.0
    phase_noise_S0: float = 0.0
    jitter_rms_s: float = 0.0
    add_phase_noise: bool = True
    rng_seed: Optional[int] = 42

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        if self.N_bits < 1:
            raise ValueError(f"N_bits must be >= 1, got {self.N_bits}")
        if self.vin_range[0] >= self.vin_range[1]:
            raise ValueError("vin_range must be (v_min, v_max) with v_min < v_max")

    @property
    def vco_config(self) -> VCOConfig:
        """Convert to :class:`VCOConfig` for phase simulation."""
        return VCOConfig(
            f0=self.f0,
            Kvco=self.Kvco,
            alpha2=self.alpha2,
            alpha3=self.alpha3,
            phase_noise_S0=self.phase_noise_S0,
            n_stages=self.N_stages,
        )

    @property
    def counter_config(self) -> PhaseCounterConfig:
        """Convert to :class:`PhaseCounterConfig`."""
        return PhaseCounterConfig(N_bits=self.N_bits, N_stages=self.N_stages)

    @property
    def noise_params(self) -> NoiseParams:
        """Convert to :class:`NoiseParams`."""
        v_min, v_max = self.vin_range
        return NoiseParams(
            phase_noise_S0=self.phase_noise_S0,
            jitter_rms_s=self.jitter_rms_s,
            N_bits=self.N_bits,
            Vfs=v_max - v_min,
        )

    @property
    def ideal_code_per_volt(self) -> float:
        """Ideal output code change per volt [LSB/V] = M * Kvco / fs."""
        M = (2**self.N_bits) * self.N_stages
        return M * self.Kvco / self.fs

    def __repr__(self) -> str:
        return (
            f"VCOADCConfig(f0={self.f0:.3g} Hz, Kvco={self.Kvco:.3g} Hz/V, "
            f"fs={self.fs:.3g} Hz, N_bits={self.N_bits}, "
            f"N_stages={self.N_stages}, Vin={self.vin_range})"
        )


# ---------------------------------------------------------------------------
# Simulation result
# ---------------------------------------------------------------------------


@dataclass
class VCOADCResult:
    """Results from a VCO-ADC behavioral simulation.

    Attributes:
        dout:        Digital output codes, length N.
        phase:       Accumulated VCO phase [rad], length N+1.
        f_inst:      Instantaneous VCO frequency [Hz], length N.
        t:           Time array [s], length N.
        config:      The :class:`VCOADCConfig` used.
        snr_db:      Estimated SNR from output spectrum [dB].
        sfdr_dbc:    SFDR from output spectrum [dBc].
        sinad_db:    SINAD from output spectrum [dB].
        enob:        Effective Number of Bits [bits].
        noise_budget: Theoretical noise budget breakdown.
    """

    dout: np.ndarray
    phase: np.ndarray
    f_inst: np.ndarray
    t: np.ndarray
    config: VCOADCConfig
    snr_db: float = 0.0
    sfdr_dbc: float = 0.0
    sinad_db: float = 0.0
    enob: float = 0.0
    noise_budget: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"VCOADCResult(N={len(self.dout)}, "
            f"SNR={self.snr_db:.2f} dB, SFDR={self.sfdr_dbc:.2f} dBc, "
            f"ENOB={self.enob:.2f} bits)"
        )

    def summary(self) -> str:
        """Return a formatted summary of simulation results."""
        cfg = self.config
        lines = [
            "=" * 50,
            "  VCO-ADC Behavioral Simulation Results",
            "=" * 50,
            f"  f0           : {cfg.f0 / 1e6:.2f} MHz",
            f"  Kvco         : {cfg.Kvco / 1e6:.2f} MHz/V",
            f"  fs (ADC)     : {cfg.fs / 1e6:.3f} MHz",
            f"  N_bits       : {cfg.N_bits}  (N_stages={cfg.N_stages})",
            f"  alpha2       : {cfg.alpha2:.2e} Hz/V²",
            f"  alpha3       : {cfg.alpha3:.2e} Hz/V³",
            "-" * 50,
            f"  SNR          : {self.snr_db:>8.2f} dB",
            f"  SFDR         : {self.sfdr_dbc:>8.2f} dBc",
            f"  SINAD        : {self.sinad_db:>8.2f} dB",
            f"  ENOB         : {self.enob:>8.2f} bits",
            "-" * 50,
        ]
        if self.noise_budget:
            lines.append("  Noise budget (theoretical):")
            for k, v in self.noise_budget.items():
                lines.append(f"    {k:<26}: {v:>7.2f} dB")
        lines.append("=" * 50)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Top-level simulation function
# ---------------------------------------------------------------------------


def simulate_vco_adc(
    config: VCOADCConfig,
    vin: np.ndarray,
    f_signal: Optional[float] = None,
    compute_metrics: bool = True,
) -> VCOADCResult:
    """Run a full open-loop VCO-ADC behavioral simulation.

    Args:
        config:          :class:`VCOADCConfig` with all ADC parameters.
        vin:             Input voltage waveform [V], length N.
        f_signal:        Input signal frequency [Hz] for metric computation.
                         If ``None``, the dominant spectral peak is used.
        compute_metrics: If ``True``, compute SNR/SFDR/SINAD/ENOB from the
                         output spectrum.  Set ``False`` for fast sweeps.

    Returns:
        :class:`VCOADCResult` with digital output and performance metrics.

    Raises:
        ValueError: If *vin* is not 1-D or is empty.

    Example:
        >>> import numpy as np
        >>> from vcoadc import VCOADCConfig, simulate_vco_adc
        >>> cfg = VCOADCConfig(f0=500e6, Kvco=100e6, fs=1e6, N_bits=10)
        >>> t = np.arange(4096) / 1e6
        >>> vin = 0.5 * np.sin(2 * np.pi * 100e3 * t)
        >>> result = simulate_vco_adc(cfg, vin, f_signal=100e3)
        >>> print(result.summary())
    """
    vin = np.asarray(vin, dtype=float)
    if vin.ndim != 1 or len(vin) == 0:
        raise ValueError("vin must be a non-empty 1-D array.")

    N = len(vin)
    t = np.arange(N) / config.fs
    rng = np.random.default_rng(config.rng_seed)

    # 1. VCO phase simulation
    vco_cfg = config.vco_config
    phase = simulate_vco_phase(
        vco_cfg,
        vin,
        fs=config.fs,
        add_phase_noise=config.add_phase_noise,
        rng=rng,
    )

    # 2. Instantaneous frequency
    f_inst = vco_cfg.frequency(vin)

    # 3. Phase counter → digital output
    counter = PhaseCounter(config.counter_config)
    dout = counter.quantize(phase, rng=rng)

    # 4. Performance metrics from output spectrum
    snr_db = sfdr_dbc = sinad_db = enob = 0.0
    if compute_metrics and len(dout) >= 64:
        try:
            from sigproc import adc_metrics as _adc_metrics

            # Normalise dout to voltage for spectral analysis
            M = (2**config.N_bits) * config.N_stages
            dout_v = (
                dout.astype(float) / M * (config.vin_range[1] - config.vin_range[0])
            )

            # Auto-detect signal frequency if not provided
            if f_signal is None:
                from sigproc import compute_spectrum as _cspec

                spec = _cspec(dout_v, fs=config.fs, window="blackman-harris")
                f_signal = spec.peak_frequency

            m = _adc_metrics(
                dout_v,
                fs=config.fs,
                f_signal=f_signal,
                window="blackman-harris",
                n_harmonics=6,
            )
            snr_db = m.snr_db
            sfdr_dbc = m.sfdr_dbc
            sinad_db = m.sinad_db
            enob = m.enob
        except ImportError:
            # signal-processing-toolkit not installed — skip metric computation
            pass

    # 5. Theoretical noise budget
    budget: dict = {}
    if f_signal is not None and f_signal > 0:
        budget = noise_budget_db(
            config.noise_params,
            f_signal=f_signal,
            f_carrier=config.f0,
        )

    return VCOADCResult(
        dout=dout,
        phase=phase,
        f_inst=f_inst,
        t=t,
        config=config,
        snr_db=snr_db,
        sfdr_dbc=sfdr_dbc,
        sinad_db=sinad_db,
        enob=enob,
        noise_budget=budget,
    )


# ---------------------------------------------------------------------------
# Transfer curve sweep
# ---------------------------------------------------------------------------


def sweep_transfer_curve(
    config: VCOADCConfig,
    n_ramp: int = 50_000,
    add_noise: bool = False,
) -> tuple[np.ndarray, np.ndarray, INLDNLResult]:
    """Sweep a full-scale DC ramp to extract the static transfer curve, INL, and DNL.

    A slow linear ramp (many samples per code) ensures good histogram
    statistics.  The ramp covers the full *vin_range*.

    Args:
        config:    :class:`VCOADCConfig`.
        n_ramp:    Number of ramp samples.  More → better DNL statistics.
        add_noise: Whether to include phase noise during the ramp sweep.
                   Set ``False`` (default) for pure static linearity testing.

    Returns:
        Tuple ``(vin_ramp, dout_ramp, inl_dnl_result)``.

    Example:
        >>> from vcoadc import VCOADCConfig, sweep_transfer_curve
        >>> cfg = VCOADCConfig(f0=500e6, Kvco=100e6, fs=1e6, N_bits=10, alpha3=-0.05)
        >>> vin, dout, linearity = sweep_transfer_curve(cfg, n_ramp=100_000)
        >>> print(linearity.summary())
    """
    v_min, v_max = config.vin_range
    vin_ramp = np.linspace(v_min, v_max, n_ramp)

    # Temporarily disable noise for static linearity
    cfg_static = VCOADCConfig(
        f0=config.f0,
        Kvco=config.Kvco,
        fs=config.fs,
        N_bits=config.N_bits,
        vin_range=config.vin_range,
        N_stages=config.N_stages,
        alpha2=config.alpha2,
        alpha3=config.alpha3,
        phase_noise_S0=config.phase_noise_S0 if add_noise else 0.0,
        jitter_rms_s=0.0,
        add_phase_noise=add_noise,
        rng_seed=config.rng_seed,
    )

    result = simulate_vco_adc(cfg_static, vin_ramp, compute_metrics=False)
    dout_ramp = result.dout

    # Shift codes to [0, M-1] for INL/DNL analysis
    M = (2**config.N_bits) * config.N_stages
    dout_shifted = (dout_ramp - int(dout_ramp.min())).astype(np.int64)
    dout_shifted = np.clip(dout_shifted, 0, M - 1)

    inl_dnl = compute_inl_dnl(
        dout_shifted,
        N_bits=config.N_bits,
        vin=vin_ramp,
        vin_range=config.vin_range,
    )
    return vin_ramp, dout_ramp, inl_dnl
