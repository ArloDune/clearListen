"""Run with:  python -m pytest tests  (from the project folder)."""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dsp  # noqa: E402
from engine import BLOCK, Engine  # noqa: E402

FS = 48000
VOICE = dict(gainDb=6, gateThreshold=-55, gateRange=-40, gateAttack=4, gateHold=80,
             gateRelease=150, gateHysteresis=4, highpass=120, lowpass=7500,
             compThreshold=-24, compRatio=2.5)


def scalar_biquad(kind, freq, x):
    b0, b1, b2, a1, a2 = dsp.rbj_coeffs(kind, freq, FS)
    x1 = x2 = y1 = y2 = 0.0
    out = []
    for xn in x:
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out.append(yn)
        x2, x1, y2, y1 = x1, xn, y1, yn
    return np.array(out)


def test_block_biquad_matches_sample_by_sample():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(BLOCK * 12) * 0.3
    for kind, f in (('highpass', 50.0), ('highpass', 400.0), ('lowpass', 2000.0), ('lowpass', 14000.0)):
        bq = dsp.BlockBiquad()
        mats = dsp.biquad_block_matrices(kind, f, FS, BLOCK)
        y = np.concatenate([bq.process(x[i:i + BLOCK], mats) for i in range(0, len(x), BLOCK)])
        assert np.max(np.abs(y - scalar_biquad(kind, f, x))) < 1e-9


def tone(freq, amp, n, fs=FS):
    t = np.arange(n) / fs
    return amp * np.sin(2 * math.pi * freq * t)


def run_chain(chain, x):
    return np.concatenate([chain.process(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)])


def test_limiter_never_exceeds_ceiling():
    chain = dsp.Chain(FS, BLOCK)
    chain.configure(dict(VOICE, gainDb=18), dsp.MAX_GAIN_X)
    y = run_chain(chain, tone(1000, 0.9, BLOCK * 200))
    assert np.max(np.abs(y)) <= dsp.LIMITER_CEILING + 1e-12


def test_gate_attenuates_quiet_noise():
    chain = dsp.Chain(FS, BLOCK)
    chain.configure(VOICE, dsp.MAX_GAIN_X)
    rng = np.random.default_rng(2)
    quiet = rng.standard_normal(BLOCK * 200) * 10 ** (-75 / 20)
    loud = tone(1000, 0.05, BLOCK * 200)
    yq = run_chain(chain, quiet)[BLOCK * 100:]
    chain2 = dsp.Chain(FS, BLOCK)
    chain2.configure(VOICE, dsp.MAX_GAIN_X)
    yl = run_chain(chain2, loud)[BLOCK * 100:]
    gain_q = np.std(yq) / np.std(quiet)
    gain_l = np.std(yl) / np.std(loud)
    assert 20 * math.log10(gain_l / gain_q) > 30      # gate range is 40 dB


def test_gain_is_capped_at_8x():
    a = dsp.Chain(FS, BLOCK)
    a.configure(dict(VOICE, gainDb=30))
    assert abs(a.settings.gain_x - dsp.MAX_GAIN_X) < 1e-9


def test_nan_from_mic_does_not_poison_the_chain():
    chain = dsp.Chain(FS, BLOCK)
    chain.configure(VOICE)
    x = np.random.default_rng(4).standard_normal(BLOCK * 20) * 0.05
    x[BLOCK * 5 + 7] = np.nan
    x[BLOCK * 6 + 1] = np.inf
    y = run_chain(chain, x)
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y[-BLOCK * 4:])) > 1e-4       # still passing audio afterwards


def test_feedback_detector_fires_on_sustained_howl_only():
    det = dsp.FeedbackDetector(FS)
    howl = tone(2500, 0.3, FS * 2)
    fired, now = None, 0.0
    for i in range(0, len(howl), BLOCK * 3):
        det.push(howl[i:i + BLOCK * 3])
        now += BLOCK * 3 / FS
        hz = det.analyze(1000 * BLOCK * 3 / FS, now)
        if hz:
            fired = (hz, now)
            break
    assert fired and abs(fired[0] - 2500) < 50 and 0.6 < fired[1] < 1.2

    det = dsp.FeedbackDetector(FS)
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(FS * 3) * 0.1
    now = 0.0
    for i in range(0, len(noise), BLOCK * 3):
        det.push(noise[i:i + BLOCK * 3])
        now += BLOCK * 3 / FS
        assert det.analyze(1000 * BLOCK * 3 / FS, now) is None


class FakeIO:
    """Feeds a howling tone, as if headphone output leaked back into the mic."""
    sample_rate = FS
    headphones = True           # what headphones_connected() reports
    safe = True                 # what output_safe() reports

    def __init__(self):
        self.t = 0
        self.written = 0
        self.opens = 0

    def thread_start(self):
        pass

    def thread_exit(self):
        pass

    def open(self, block):
        from engine import AudioError
        self.opens += 1
        if self.headphones is False:
            raise AudioError('no_headphones', 'none')
        self.block = block

    def close(self):
        pass

    def read(self):
        time.sleep(self.block / FS / 4)
        x = tone(3000, 0.3, self.block + self.t)[self.t:]
        self.t += self.block
        return x

    def write(self, y):
        self.written += 1

    def output_safe(self):
        return self.safe

    def headphones_connected(self):
        return self.headphones


def drain(engine, timeout):
    end, seen = time.time() + timeout, []
    while time.time() < end:
        try:
            seen.append(engine.events.get(timeout=0.05))
        except Exception:
            pass
    return seen


def test_engine_ducks_on_feedback_and_resumes():
    eng = Engine(FakeIO, VOICE)
    eng.start()
    events = drain(eng, 1.2)
    kinds = [e[0] for e in events]
    assert 'started' in kinds and 'feedback' in kinds
    assert eng.state == 'ducked'
    assert eng.take_meters() is not None
    eng.resume()
    assert eng.state == 'running'
    eng.stop()
    eng.join()
    assert eng.state == 'idle'
    assert ('stopped', 'user') in drain(eng, 0.2)


def test_engine_reports_start_failure():
    from engine import AudioError

    def bad():
        raise AudioError('permission', 'nope')
    eng = Engine(bad, VOICE)
    eng.start()
    assert eng.events.get(timeout=1)[:2] == ('start_failed', 'permission')
    assert eng.state == 'idle'


def test_block_processing_is_fast_enough():
    chain = dsp.Chain(FS, BLOCK)
    chain.configure(VOICE, dsp.MAX_GAIN_X)
    x = tone(500, 0.1, BLOCK)
    for _ in range(50):
        chain.process(x)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        chain.process(x)
    per_block_ms = (time.perf_counter() - t0) / n * 1000
    print('per block: %.3f ms of a %.2f ms budget' % (per_block_ms, 1000 * BLOCK / FS))
    assert per_block_ms < 1000 * BLOCK / FS / 4


def test_engine_refuses_to_start_without_headphones():
    class NoHP(FakeIO):
        headphones = False
    eng = Engine(NoHP, VOICE)
    eng.start()
    assert eng.events.get(timeout=1)[:2] == ('start_failed', 'no_headphones')
    eng.join()
    assert eng.state == 'idle'


def test_engine_stops_before_writing_when_output_leaves_headphones():
    class Unplug(FakeIO):
        def read(self):
            x = super().read()
            if self.t >= BLOCK * 30 and self.safe:
                self.safe = False           # e.g. AUDIO_BECOMING_NOISY arrived
                self.written_at_unplug = self.written
            return x
    io = Unplug()
    eng = Engine(lambda: io, VOICE)
    eng.start()
    eng.join(2.0)
    assert eng.state == 'idle'
    assert io.written_at_unplug > 0
    assert io.written == io.written_at_unplug   # the block read after it was never written
    assert ('stopped', 'headphones_lost') in drain(eng, 0.2)


def test_engine_stops_when_device_poll_loses_headphones():
    io = FakeIO()
    eng = Engine(lambda: io, VOICE)
    eng.start()
    time.sleep(0.2)
    io.headphones = False
    eng.join(1.0)
    assert eng.state == 'idle'
    assert ('stopped', 'headphones_lost') in drain(eng, 0.2)


def test_recovery_does_not_reopen_without_headphones():
    from engine import AudioError

    class Flaky(FakeIO):
        def read(self):
            if self.opens == 1 and self.t > BLOCK * 20:
                self.headphones = False     # stream dies because headphones went away
                raise AudioError('lost', 'device gone')
            return super().read()
    io = Flaky()
    eng = Engine(lambda: io, VOICE)
    eng.start()
    eng.join(2.0)
    assert eng.state == 'idle'
    assert ('stopped', 'headphones_lost') in drain(eng, 0.2)


def test_desktop_output_classification():
    from platform_desktop import classify_output
    assert classify_output('MacBook Air Speakers') is False
    assert classify_output('External Headphones') is True
    assert classify_output("Someone's AirPods Pro") is True
    assert classify_output('LG UltraFine Display Audio') is None


def test_engine_sends_microphone_choice_to_the_audio_io():
    class MicIO(FakeIO):
        def __init__(self):
            super().__init__()
            self.mic_calls = []

        def set_mic_pref(self, pref):
            self.mic_calls.append(pref)
    io = MicIO()
    eng = Engine(lambda: io, VOICE, mic='headset')
    eng.set_mic('phone')                    # not running yet: stored, applied at start
    assert io.mic_calls == []
    eng.start()
    assert io.mic_calls == ['phone']        # handed over before the stream opens
    time.sleep(0.1)
    eng.set_mic('headset')                  # while listening: applied straight away
    assert io.mic_calls == ['phone', 'headset']
    eng.stop()
    eng.join()
    eng.set_mic('phone')                    # stopped: nothing to re-route
    assert io.mic_calls == ['phone', 'headset']


def test_engine_works_with_audio_io_that_has_no_microphone_choice():
    eng = Engine(FakeIO, VOICE)             # FakeIO, like the desktop IO, has no set_mic_pref
    eng.set_mic('headset')
    eng.start()
    time.sleep(0.1)
    assert eng.is_live
    eng.stop()
    eng.join()
