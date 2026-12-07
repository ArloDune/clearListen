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


class ScalarCascade:
    """Reference: the same biquads run one sample at a time, state kept per stage."""

    def __init__(self, n):
        self.st = [[0.0, 0.0, 0.0, 0.0] for _ in range(n)]

    def run(self, stages, x):
        coefs = [dsp.rbj_coeffs(k, f, FS, g) for k, f, g in stages]
        out = []
        for v in x:
            for st, (b0, b1, b2, a1, a2) in zip(self.st, coefs):
                x1, x2, y1, y2 = st
                y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                st[:] = (v, x1, y, y1)
                v = y
            out.append(v)
        return np.array(out)


def test_filter_cascade_matches_sample_by_sample():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(BLOCK * 12) * 0.3
    settings = [  # changed mid-stream, as when a slider moves
        (('highpass', 50.0, 0.0), ('lowpass', 14000.0, 0.0), ('highshelf', 2000.0, 0.0)),
        (('highpass', 120.0, 0.0), ('lowpass', 10000.0, 0.0), ('highshelf', 2000.0, 6.0)),
        (('highpass', 400.0, 0.0), ('lowpass', 2000.0, 0.0), ('highshelf', 2000.0, 12.0)),
    ]
    blk, ref, ys, yr = dsp.BlockCascade(3), ScalarCascade(3), [], []
    for i in range(0, len(x), BLOCK):
        stages = settings[(i // BLOCK) // 4]
        ys.append(blk.process(x[i:i + BLOCK], dsp.cascade_block_matrices(stages, FS, BLOCK)))
        yr.append(ref.run(stages, x[i:i + BLOCK]))
    assert np.max(np.abs(np.concatenate(ys) - np.concatenate(yr))) < 1e-9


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


def test_gain_is_capped():
    a = dsp.Chain(FS, BLOCK)
    a.configure(dict(VOICE, gainDb=50))
    assert abs(a.settings.gain_x - dsp.MAX_GAIN_X) < 1e-9


def rms_db(v):
    return 20 * math.log10(math.sqrt(float(np.mean(v ** 2))) + 1e-12)


N1 = BLOCK * (FS // BLOCK)           # about one second, in whole blocks

# Gate wide open, no compression, no clarity: only the output gain should act.
PLAIN = dict(VOICE, gateThreshold=-80, gateRange=0, compRatio=1, clarity=0,
             highpass=50, lowpass=14000)


def test_gain_is_exactly_what_the_slider_says():
    for gain_db in (0, 12, 24):
        chain = dsp.Chain(FS, BLOCK)
        chain.configure(dict(PLAIN, gainDb=gain_db))
        x = tone(1000, 10 ** (-40 / 20), N1)
        y = run_chain(chain, x)[FS // 2:]
        assert abs(rms_db(y) - rms_db(x[FS // 2:]) - gain_db) < 0.3


def test_gate_turns_quiet_sounds_down_by_its_range_only():
    rng = np.random.default_rng(5)
    hiss = rng.standard_normal(N1) * 10 ** (-75 / 20)
    levels = {}
    for rng_db in (0, -12):
        chain = dsp.Chain(FS, BLOCK)
        chain.configure(dict(PLAIN, gateThreshold=-55, gateRange=rng_db))
        levels[rng_db] = rms_db(run_chain(chain, hiss)[FS // 2:])
    assert abs((levels[0] - levels[-12]) - 12) < 1.0      # turned down 12 dB, not muted


def test_clarity_boosts_treble_not_bass():
    def level(f, clarity):
        chain = dsp.Chain(FS, BLOCK)
        chain.configure(dict(PLAIN, clarity=clarity))
        return rms_db(run_chain(chain, tone(f, 0.01, N1))[FS // 2:])
    assert abs(level(500, 9) - level(500, 0)) < 1.0         # low pitches untouched
    assert abs((level(6000, 9) - level(6000, 0)) - 9) < 1.0  # high pitches +9 dB


def test_no_hidden_distortion_below_the_limiter():
    chain = dsp.Chain(FS, BLOCK)
    chain.configure(dict(PLAIN, gainDb=6))
    y = run_chain(chain, tone(1000, 10 ** (-20 / 20), N1))[FS // 2:]
    assert thd(y, 1000) < 0.001                              # under 0.1 %


def thd(y, f):
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))

    def peak(h):
        k = int(round(h * f * len(y) / FS))
        return spec[k - 3:k + 4].max()
    return math.sqrt(sum(peak(h) ** 2 for h in range(2, 8))) / peak(1)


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


def test_speech_enhancement_switch_reopens_the_mic_while_listening():
    class EnhIO(FakeIO):
        def __init__(self):
            super().__init__()
            self.enh_calls = []

        def set_enhance(self, on):
            self.enh_calls.append(on)
    io = EnhIO()
    eng = Engine(lambda: io, VOICE, enhance=False)
    eng.start()
    time.sleep(0.15)
    assert io.enh_calls == [False] and io.opens == 1     # set before the mic first opens
    eng.set_enhance(True)
    time.sleep(0.15)
    assert io.enh_calls == [False, True]
    assert io.opens == 2                                  # reopened once, by the audio thread
    assert eng.is_live
    assert not any(e[0] in ('recovering', 'stopped') for e in drain(eng, 0.1))
    eng.stop()
    eng.join()
    eng.set_enhance(False)                                # stopped: stored for next start only
    assert io.opens == 2 and io.enh_calls == [False, True]


def test_speech_enhancement_is_ignored_where_the_io_has_no_such_option():
    io = FakeIO()                                         # like the desktop IO
    eng = Engine(lambda: io, VOICE)
    eng.start()
    time.sleep(0.1)
    eng.set_enhance(False)
    time.sleep(0.1)
    assert io.opens == 1 and eng.is_live
    eng.stop()
    eng.join()
