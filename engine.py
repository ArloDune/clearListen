"""Real-time engine: owns the audio thread, the DSP chain and the safety guards.

Clear Listen plays through headphones only. The engine refuses to start
without them and stops the moment the platform reports that output is no
longer going to headphones (checked before every block is written, plus a
device poll every 100 ms as a backstop).

The UI talks to it with start/stop/set_params/resume and reads back state,
meter levels and an event queue. Nothing here touches Kivy, so it can be
tested without a screen.
"""
from __future__ import annotations

import math
import queue
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np

from dsp import MAX_GAIN_X, Chain, FeedbackDetector

BLOCK = 256               # frames per read/process/write (5.3 ms at 48 kHz)
FEEDBACK_EVERY = 3        # run the howl detector every 3 blocks (~16 ms)
FEEDBACK_GUARD = True     # mute on sustained howl (headphone leakage at high gain)
DEVICE_POLL_S = 0.1       # backstop poll: are headphones still connected?
RECOVER_ATTEMPTS = 3


class AudioError(Exception):
    """kind is one of: permission, no_device, no_headphones, busy, unsupported,
    lost, other."""

    def __init__(self, kind: str, message: str = ''):
        super().__init__(message or kind)
        self.kind = kind


class Engine:
    """States: idle -> starting -> running <-> ducked -> stopping -> idle.

    Events put on self.events (read them from the UI thread):
      ('started',) ('start_failed', kind, msg) ('stopped', reason)
      ('feedback', hz) ('recovering', msg) ('recovered',) ('error', msg)
    stop reasons: user, pause, lost, headphones_lost
    """

    def __init__(self, io_factory: Callable, params: dict, mic: str = 'phone', enhance: bool = True):
        # Hand the GIL to the audio thread more often than the 5 ms default.
        sys.setswitchinterval(0.002)
        self._io_factory = io_factory
        self._params = dict(params)
        self._mic = mic
        self._enhance = enhance
        self._reopen_requested = False
        self.events: 'queue.Queue[tuple]' = queue.Queue()
        self._lock = threading.RLock()
        self._state = 'idle'
        self._stop = threading.Event()
        self._stop_reason = 'user'
        self._thread: Optional[threading.Thread] = None
        self._io = None
        self._chain: Optional[Chain] = None
        self._fb: Optional[FeedbackDetector] = None
        self._now = 0.0
        self._meter_lock = threading.Lock()
        self._meter = [0.0, 0, 0.0, 0.0, 0, 0.0]

    # ------------------------------------------------------------ public API
    @property
    def state(self) -> str:
        return self._state

    @property
    def is_live(self) -> bool:
        return self._state in ('running', 'ducked')

    def start(self):
        with self._lock:
            if self._state != 'idle':
                return
            self._state = 'starting'
            self._stop.clear()
            self._stop_reason = 'user'
        try:
            io = self._io_factory()
        except AudioError as e:
            self._fail(e)
            return
        except Exception as e:  # noqa: BLE001
            self._fail(AudioError('other', str(e)))
            return
        self._io = io
        self._send_mic(io)
        self._send_enhance(io)
        self._reopen_requested = False
        self._chain = Chain(io.sample_rate, BLOCK)
        self._chain.configure(self._params, MAX_GAIN_X)
        self._fb = FeedbackDetector(io.sample_rate)
        self._now = 0.0
        self._thread = threading.Thread(target=self._run, name='clearlisten-audio', daemon=True)
        self._thread.start()

    def stop(self, reason: str = 'user'):
        with self._lock:
            if self._state in ('idle', 'stopping'):
                return
            self._state = 'stopping'
            self._stop_reason = reason
            self._stop.set()

    def join(self, timeout: float = 1.0):
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout)

    def set_params(self, params: dict):
        self._params = dict(params)
        chain = self._chain
        if chain is not None:
            chain.configure(self._params, MAX_GAIN_X)

    def set_mic(self, mic: str):
        """'phone' or 'headset': which microphone to record from."""
        self._mic = mic
        io = self._io
        if io is not None and self.is_live:
            self._send_mic(io)

    def set_enhance(self, on: bool):
        """Phone's own speech processing on/off. The recorder has to be
        reopened for it, which the audio thread does between two blocks."""
        self._enhance = bool(on)
        io = self._io
        if io is not None and self.is_live and self._send_enhance(io):
            self._reopen_requested = True

    def _send_enhance(self, io) -> bool:
        setter = getattr(io, 'set_enhance', None)       # desktop has no choice
        if setter is None:
            return False
        try:
            setter(self._enhance)
            return True
        except Exception:  # noqa: BLE001 — never stop audio over this
            return False

    def _send_mic(self, io):
        setter = getattr(io, 'set_mic_pref', None)     # desktop has no choice
        if setter is not None:
            try:
                setter(self._mic)
            except Exception:  # noqa: BLE001 — never stop audio over this
                pass

    def resume(self):
        """Leave the feedback-muted state."""
        with self._lock:
            if self._state != 'ducked':
                return
            self._state = 'running'
            self._chain.ducked = False
            self._fb.suspicious_ms = 0.0
            self._fb.cooldown_until = self._now + 2.0

    def take_meters(self):
        """(in_rms_db, in_peak_db, out_rms_db, out_peak_db) since last call, or None."""
        with self._meter_lock:
            m = self._meter
            self._meter = [0.0, 0, 0.0, 0.0, 0, 0.0]
        if m[1] == 0 or m[4] == 0:
            return None

        def db(v):
            return 20.0 * math.log10(v + 1e-9)

        return (db(math.sqrt(m[0] / m[1])), db(m[2]), db(math.sqrt(m[3] / m[4])), db(m[5]))

    # ------------------------------------------------------------ internals
    def _fail(self, err: AudioError):
        with self._lock:
            self._state = 'idle'
        self.events.put(('start_failed', err.kind, str(err)))

    def _accumulate_meters(self, x: np.ndarray, y: np.ndarray):
        xs, xp = float(np.dot(x, x)), float(np.max(np.abs(x)))
        ys, yp = float(np.dot(y, y)), float(np.max(np.abs(y)))
        with self._meter_lock:
            m = self._meter
            m[0] += xs
            m[1] += len(x)
            m[2] = max(m[2], xp)
            m[3] += ys
            m[4] += len(y)
            m[5] = max(m[5], yp)

    def _check_feedback(self, dt_ms: float):
        fb = self._fb
        if self._state != 'running' or not FEEDBACK_GUARD:
            fb.suspicious_ms = 0.0
            return
        hz = fb.analyze(dt_ms, self._now)
        if hz is None:
            return
        with self._lock:
            if self._state != 'running':
                return
            self._state = 'ducked'
            self._chain.ducked = True
        self.events.put(('feedback', hz))

    def _reopen(self, io) -> Optional[str]:
        """Reopen after a stream error. Returns None on success, else a stop reason."""
        last = None
        for attempt in range(RECOVER_ATTEMPTS):
            if self._stop.is_set():
                return None
            try:
                io.close()
            except Exception:  # noqa: BLE001
                pass
            if attempt:
                time.sleep(0.25 * attempt)
            try:
                io.open(BLOCK)
                self._fb.suspicious_ms = 0.0
                self._fb.cooldown_until = self._now + 1.0
                return None
            except AudioError as e:
                if e.kind == 'no_headphones':
                    return 'headphones_lost'
                last = e
            except Exception as e:  # noqa: BLE001
                last = e
        return 'lost' if last is not None else None

    def _run(self):
        io, chain, fb = self._io, self._chain, self._fb
        fs = io.sample_rate
        block_ms = 1000.0 * BLOCK / fs
        reason: Optional[str] = None
        try:
            io.thread_start()
            try:
                io.open(BLOCK)
            except AudioError as e:
                reason = 'start_failed'
                self.events.put(('start_failed', e.kind, str(e)))
                return
            except Exception as e:  # noqa: BLE001
                reason = 'start_failed'
                self.events.put(('start_failed', 'other', str(e)))
                return

            with self._lock:
                if self._stop.is_set():
                    return
                self._state = 'running'
            self.events.put(('started',))

            frames = blocks = 0
            next_poll = DEVICE_POLL_S
            while not self._stop.is_set():
                if self._reopen_requested:          # speech enhancement switched
                    self._reopen_requested = False
                    why = self._reopen(io)
                    if why is not None:
                        reason = why
                        break
                    continue
                try:
                    x = io.read()
                    y = chain.process(x)
                    # Never write a block unless output is still on headphones.
                    if not io.output_safe():
                        reason = 'headphones_lost'
                        break
                    io.write(y)
                except AudioError as e:
                    if self._stop.is_set():
                        break
                    self.events.put(('recovering', str(e)))
                    why = self._reopen(io)
                    if why is not None:
                        reason = why
                        break
                    if not self._stop.is_set():
                        self.events.put(('recovered',))
                    continue

                frames += BLOCK
                blocks += 1
                self._now = frames / fs
                self._accumulate_meters(x, y)
                fb.push(x)
                if blocks % FEEDBACK_EVERY == 0:
                    self._check_feedback(block_ms * FEEDBACK_EVERY)
                if self._now >= next_poll:
                    next_poll = self._now + DEVICE_POLL_S
                    if io.headphones_connected() is False:
                        reason = 'headphones_lost'
                        break
        except Exception as e:  # noqa: BLE001 — never let the thread die silently
            reason = 'lost'
            self.events.put(('error', repr(e)))
        finally:
            try:
                io.close()          # drops any queued output immediately
            except Exception:  # noqa: BLE001
                pass
            chain.ducked = False
            with self._lock:
                if reason is None:
                    reason = self._stop_reason
                self._state = 'idle'
            if reason != 'start_failed':
                self.events.put(('stopped', reason))
            try:
                io.thread_exit()
            except Exception:  # noqa: BLE001
                pass
