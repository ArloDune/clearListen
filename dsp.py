"""Signal chain for Clear Listen.

Mono float64 blocks in, mono float64 blocks out. Pure numpy, so it runs the
same on Android (python-for-android) and on a desktop for testing.

Chain, in the same order as the original Web Audio graph:

    noise gate -> high-pass -> low-pass -> compressor -> soft clip
    -> output gain -> peak limiter (hard ceiling at -6 dBFS)

Python is too slow for a per-sample loop at 48 kHz, so:

* The biquads are exact but loop-free: each block is filtered with a
  precomputed matrix (impulse response + response to the filter state).
* The gate, compressor and limiter run their control logic once per
  SUB-sample sub-block (0.33 ms at 48 kHz) and interpolate the gain inside
  it. That is a few thousand Python iterations per second.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import List, Optional, Tuple

import numpy as np

SUB = 16                                    # samples per control sub-block
LIMITER_CEILING_DB = -6.0
LIMITER_CEILING = 10.0 ** (LIMITER_CEILING_DB / 20.0)
MAX_GAIN_X = 8.0                            # output gain cap (headphones only)

FB_WINDOW_HZ = (200.0, 6000.0)
FB_PEAK_DB = -42.0
FB_PROMINENCE_DB = 16.0
FB_SUSTAIN_MS = 700.0
FB_COOLDOWN_S = 3.0
FB_FFT = 2048
FB_SMOOTHING = 0.6

_TANH2 = math.tanh(2.0)


def db_to_x(db: float) -> float:
    return 10.0 ** (db / 20.0)


def one_pole(tau_s: float, n: int, fs: float) -> float:
    """Fraction a one-pole smoother with time constant tau moves in n samples."""
    return 1.0 - math.exp(-n / (fs * max(tau_s, 1e-6)))


def sub_peaks(x: np.ndarray) -> List[float]:
    return np.abs(x).reshape(-1, SUB).max(axis=1).tolist()


class Ramp:
    """Turns per-sub-block (start, end) gains into a per-sample gain curve."""

    def __init__(self, block: int):
        self.frac = np.tile(np.arange(1, SUB + 1, dtype=np.float64) / SUB, block // SUB)

    def curve(self, start: List[float], end: List[float]) -> np.ndarray:
        s = np.asarray(start)
        return np.repeat(s, SUB) + np.repeat(np.asarray(end) - s, SUB) * self.frac


# --------------------------------------------------------------------------
# Biquad filters (RBJ cookbook), applied block-wise without a Python loop
# --------------------------------------------------------------------------
def rbj_coeffs(kind: str, freq: float, fs: float, q: float = 0.7071):
    freq = min(max(freq, 10.0), 0.45 * fs)
    w0 = 2.0 * math.pi * freq / fs
    cw, alpha = math.cos(w0), math.sin(w0) / (2.0 * q)
    a0 = 1.0 + alpha
    if kind == 'lowpass':
        b0 = b2 = (1.0 - cw) / 2.0
        b1 = 1.0 - cw
    elif kind == 'highpass':
        b0 = b2 = (1.0 + cw) / 2.0
        b1 = -(1.0 + cw)
    else:
        raise ValueError(kind)
    return b0 / a0, b1 / a0, b2 / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0


# Each entry holds a block x block float64 matrix (512 KB at 256), so keep the
# cache small: 16 entries is ~8 MB, plenty for slider drags and preset swaps.
@lru_cache(maxsize=16)
def biquad_block_matrices(kind: str, freq: float, fs: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (H, S) so that y = H @ x + S @ state is the exact filter output
    for an n-sample block, with direct-form-I state (x[-1], x[-2], y[-1], y[-2])."""
    b0, b1, b2, a1, a2 = rbj_coeffs(kind, freq, fs)

    def run(xn, x1, x2, y1, y2):
        out = [0.0] * n
        for i in range(n):
            yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[i] = yn
            x2, x1, y2, y1, xn = x1, xn, y1, yn, 0.0
        return out

    h = np.array(run(1.0, 0.0, 0.0, 0.0, 0.0))
    lag = np.subtract.outer(np.arange(n), np.arange(n))
    H = np.where(lag >= 0, h[np.clip(lag, 0, n - 1)], 0.0)
    units = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    S = np.array([run(0.0, *u) for u in units]).T
    H.setflags(write=False)
    S.setflags(write=False)
    return H, S


class BlockBiquad:
    def __init__(self):
        self.state = np.zeros(4)

    def process(self, x: np.ndarray, mats) -> np.ndarray:
        H, S = mats
        y = H @ x + S @ self.state
        self.state[:] = (x[-1], x[-2], y[-1], y[-2])
        return y


# --------------------------------------------------------------------------
# Dynamics
# --------------------------------------------------------------------------
class Gate:
    """Noise gate with hold and hysteresis (port of the original worklet)."""

    def __init__(self, fs: int):
        self.fs = fs
        self.det = one_pole(0.010, SUB, fs)      # 10 ms envelope follower
        self.env = 0.0
        self.gain = 0.0
        self.is_open = False
        self.hold = 0

    def gains(self, x, s):
        fs = self.fs
        atk = one_pole(s.gate_attack_s, SUB, fs)
        rel = one_pole(s.gate_release_s, SUB, fs)
        hold_n = int(s.gate_hold_s * fs / SUB)
        thr = s.gate_threshold_db
        low = thr - s.gate_hysteresis_db
        closed = s.gate_closed_x
        env, gain, is_open, hold, det = self.env, self.gain, self.is_open, self.hold, self.det
        start, end = [], []
        for pk in sub_peaks(x):
            env += (pk - env) * det
            lvl = 20.0 * math.log10(env + 1e-9)
            if not is_open:
                if lvl > thr:
                    is_open, hold = True, hold_n
            elif lvl > low:
                hold = hold_n
            elif hold > 0:
                hold -= 1
            else:
                is_open = False
            target = 1.0 if is_open else closed
            start.append(gain)
            gain += (target - gain) * (atk if target > gain else rel)
            end.append(gain)
        self.env, self.gain, self.is_open, self.hold = env, gain, is_open, hold
        return start, end


class Compressor:
    """Soft-knee feed-forward compressor modelled on the Web Audio
    DynamicsCompressorNode (12 dB knee, 6 ms attack, 200 ms release, and the
    same automatic make-up gain browsers apply)."""

    KNEE_DB = 12.0

    def __init__(self, fs: int):
        self.atk = one_pole(0.006, SUB, fs)
        self.rel = one_pole(0.200, SUB, fs)
        self.gr_db = 0.0
        self.last: Optional[float] = None

    @staticmethod
    def static_gr(level_db: float, thr: float, ratio: float, knee: float) -> float:
        over = level_db - thr
        slope = 1.0 / ratio - 1.0
        if 2.0 * over < -knee:
            return 0.0
        if 2.0 * abs(over) <= knee:
            return slope * (over + knee / 2.0) ** 2 / (2.0 * knee)
        return slope * over

    def gains(self, x, thr: float, ratio: float):
        knee = self.KNEE_DB
        makeup = -0.6 * self.static_gr(0.0, thr, ratio, knee)
        gr = self.gr_db
        prev = self.last if self.last is not None else db_to_x(gr + makeup)
        start, end = [], []
        for pk in sub_peaks(x):
            target = self.static_gr(20.0 * math.log10(pk + 1e-9), thr, ratio, knee)
            gr += (target - gr) * (self.atk if target < gr else self.rel)
            g = 10.0 ** ((gr + makeup) / 20.0)
            start.append(prev)
            end.append(g)
            prev = g
        self.gr_db, self.last = gr, prev
        return start, end


class Limiter:
    """Peak limiter: instant attack per sub-block, 120 ms release.
    Output can never exceed the ceiling (a hard clip backs it up)."""

    def __init__(self, fs: int):
        self.rel = one_pole(0.120, SUB, fs)
        self.gain = 1.0

    def gains(self, x):
        g, rel, ceil = self.gain, self.rel, LIMITER_CEILING
        start, end = [], []
        for pk in sub_peaks(x):
            target = 1.0 if pk <= ceil else ceil / pk
            if target < g:
                g = target
                start.append(g)
            else:
                start.append(g)
                g += (target - g) * rel
            end.append(g)
        self.gain = g
        return start, end


class SmoothGain:
    """Output gain with exponential smoothing (like AudioParam.setTargetAtTime)."""

    def __init__(self, fs: int, block: int):
        self.fs = fs
        self.idx = np.arange(1, block + 1, dtype=np.float64)
        self.value: Optional[float] = None

    def process(self, x, target: float, tau: float):
        if self.value is None:
            self.value = target
        g = target + (self.value - target) * np.exp(-self.idx / (self.fs * tau))
        self.value = float(g[-1])
        return x * g


def soft_clip(x: np.ndarray) -> np.ndarray:
    """tanh curve of the original WaveShaper (amount 2, inputs clamped to +/-1)."""
    return np.tanh(2.0 * np.clip(x, -1.0, 1.0)) / _TANH2


# --------------------------------------------------------------------------
# Feedback (howl) detector — same thresholds as the original
# --------------------------------------------------------------------------
class FeedbackDetector:
    def __init__(self, fs: int):
        self.fs = fs
        self.hist = np.zeros(FB_FFT)
        self.win = np.blackman(FB_FFT)
        self.smooth = np.zeros(FB_FFT // 2)
        self.bin_hz = fs / FB_FFT
        nbins = FB_FFT // 2
        self.lo = max(1, int(FB_WINDOW_HZ[0] / self.bin_hz))
        self.hi = min(nbins - 2, int(FB_WINDOW_HZ[1] / self.bin_hz))
        self.suspicious_ms = 0.0
        self.cooldown_until = 0.0

    def push(self, x: np.ndarray):
        n = len(x)
        if n >= FB_FFT:
            self.hist = x[-FB_FFT:].copy()
        else:
            self.hist = np.concatenate((self.hist[n:], x))

    def analyze(self, dt_ms: float, now_s: float) -> Optional[float]:
        """Return the howl frequency in Hz when feedback is confirmed, else None."""
        if now_s < self.cooldown_until:
            return None
        mag = np.abs(np.fft.rfft(self.hist * self.win))[: FB_FFT // 2] / FB_FFT
        self.smooth = FB_SMOOTHING * self.smooth + (1.0 - FB_SMOOTHING) * mag
        band = 20.0 * np.log10(self.smooth[self.lo: self.hi + 1] + 1e-12)
        i = int(np.argmax(band))
        peak = float(band[i])
        prominence = peak - float(np.median(band))
        if peak > FB_PEAK_DB and prominence > FB_PROMINENCE_DB:
            self.suspicious_ms += dt_ms
        else:
            self.suspicious_ms = max(0.0, self.suspicious_ms - 2.0 * dt_ms)
        if self.suspicious_ms >= FB_SUSTAIN_MS:
            self.suspicious_ms = 0.0
            self.cooldown_until = now_s + FB_COOLDOWN_S
            return (self.lo + i) * self.bin_hz
        return None


# --------------------------------------------------------------------------
# Whole chain
# --------------------------------------------------------------------------
class Settings:
    """Immutable snapshot of parameters, swapped atomically by configure()."""
    __slots__ = ('gate_threshold_db', 'gate_closed_x', 'gate_attack_s', 'gate_hold_s',
                 'gate_release_s', 'gate_hysteresis_db', 'hp', 'lp',
                 'comp_threshold_db', 'comp_ratio', 'gain_x')


class Chain:
    def __init__(self, fs: int, block: int):
        if block % SUB:
            raise ValueError('block size must be a multiple of %d' % SUB)
        self.fs, self.block = fs, block
        self.ramp = Ramp(block)
        self.gate = Gate(fs)
        self.hp = BlockBiquad()
        self.lp = BlockBiquad()
        self.comp = Compressor(fs)
        self.out_gain = SmoothGain(fs, block)
        self.limiter = Limiter(fs)
        self.settings: Optional[Settings] = None
        self.ducked = False

    def configure(self, p: dict, max_gain_x: float = MAX_GAIN_X):
        s = Settings()
        s.gate_threshold_db = float(p['gateThreshold'])
        s.gate_closed_x = db_to_x(float(p['gateRange']))
        s.gate_attack_s = float(p['gateAttack']) / 1000.0
        s.gate_hold_s = float(p['gateHold']) / 1000.0
        s.gate_release_s = float(p['gateRelease']) / 1000.0
        s.gate_hysteresis_db = float(p['gateHysteresis'])
        s.hp = biquad_block_matrices('highpass', float(p['highpass']), self.fs, self.block)
        s.lp = biquad_block_matrices('lowpass', float(p['lowpass']), self.fs, self.block)
        s.comp_threshold_db = float(p['compThreshold'])
        s.comp_ratio = max(1.0, float(p['compRatio']))
        s.gain_x = min(db_to_x(float(p['gainDb'])), max_gain_x)
        self.settings = s

    def process(self, x: np.ndarray) -> np.ndarray:
        s, ramp = self.settings, self.ramp
        # One NaN/inf from the mic would poison the filter state for good.
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = x * ramp.curve(*self.gate.gains(x, s))
        y = self.hp.process(y, s.hp)
        y = self.lp.process(y, s.lp)
        y = y * ramp.curve(*self.comp.gains(y, s.comp_threshold_db, s.comp_ratio))
        y = soft_clip(y)
        if self.ducked:
            y = self.out_gain.process(y, 1e-4, 0.008)
        else:
            y = self.out_gain.process(y, s.gain_x, 0.02)
        y = y * ramp.curve(*self.limiter.gains(y))
        np.clip(y, -LIMITER_CEILING, LIMITER_CEILING, out=y)
        return y
