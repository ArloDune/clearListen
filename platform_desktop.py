"""Desktop stand-in so the app (UI + DSP) can be tried on a PC or Mac.

Audio uses the optional `sounddevice` package (pip install sounddevice).
Headphones only, as on Android: if the default output device is clearly a
built-in speaker (macOS calls it e.g. "MacBook Air Speakers"), listening
won't start. The stream stays bound to the device it opened on, so pulling
the headphones out never moves the sound to the speakers.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from engine import AudioError

_HEADPHONE_WORDS = ('headphone', 'headset', 'airpods', 'earpods', 'buds', 'earphone')


def classify_output(name: str) -> Optional[bool]:
    """True = headphones, False = speakers, None = can't tell from the name."""
    n = (name or '').lower()
    if any(w in n for w in _HEADPHONE_WORDS):
        return True
    if 'speaker' in n:
        return False
    return None


class DesktopAudioIO:
    sample_rate = 48000

    def __init__(self):
        try:
            import sounddevice  # noqa: F401
        except Exception as e:  # ImportError, or PortAudio missing (OSError)
            raise AudioError('unsupported', 'Desktop audio needs `pip install sounddevice` (%s)' % e)
        import sounddevice as sd
        self._sd = sd
        self._stream = None
        self._block = 0
        self._hp: Optional[bool] = None
        self.output_name = ''

    def thread_start(self):
        pass

    def thread_exit(self):
        pass

    def _refresh_devices(self):
        # PortAudio caches the device list; re-scan so we see the current default.
        try:
            self._sd._terminate()
            self._sd._initialize()
        except Exception:  # noqa: BLE001
            pass

    def open(self, block: int):
        self.close()
        self._block = block
        self._refresh_devices()
        try:
            self.output_name = str(self._sd.query_devices(kind='output')['name'])
        except Exception:  # noqa: BLE001
            self.output_name = ''
        self._hp = classify_output(self.output_name)
        if self._hp is False:
            raise AudioError('no_headphones', 'Default output is "%s"' % self.output_name)
        try:
            self._stream = self._sd.Stream(samplerate=self.sample_rate, blocksize=block,
                                           channels=1, dtype='float32', latency='low')
            self._stream.start()
        except Exception as e:  # noqa: BLE001
            self._stream = None
            msg = str(e)
            kind = 'no_device' if 'device' in msg.lower() else 'other'
            raise AudioError(kind, msg)

    def close(self):
        if self._stream is not None:
            try:
                self._stream.abort()      # drop queued output, don't play it out
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

    def read(self) -> np.ndarray:
        try:
            data, _overflowed = self._stream.read(self._block)
        except Exception as e:  # noqa: BLE001
            raise AudioError('lost', str(e))
        return data[:, 0].astype(np.float64)

    def write(self, y: np.ndarray):
        try:
            self._stream.write(y.astype(np.float32).reshape(-1, 1))
        except Exception as e:  # noqa: BLE001
            raise AudioError('lost', str(e))

    def output_safe(self) -> bool:
        return True       # the stream is bound to the device checked in open()

    def headphones_connected(self) -> Optional[bool]:
        return self._hp


def create_audio_io():
    return DesktopAudioIO()


def request_mic_permission(callback: Callable[[bool], None]):
    callback(True)


def permission_hint() -> str:
    return ('macOS: System Settings > Privacy & Security > Microphone, allow your Terminal app, '
            'then restart it.')


def open_app_settings():
    pass


def keep_screen_on(on: bool):
    pass


def vibrate(pattern_ms):
    pass
