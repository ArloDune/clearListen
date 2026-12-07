"""Clear Listen — hearing amplifier for Android (Kivy + pyjnius + numpy).

Python 3.9+. Build for Android with Buildozer (see README.md); on a desktop
you can run `python main.py` to try the UI (audio needs `sounddevice`).
"""
from __future__ import annotations

import json
import math
import os
import time

from kivy.animation import Animation
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics.texture import Texture
from kivy.properties import (BooleanProperty, NumericProperty, ObjectProperty,
                             StringProperty)
from kivy.uix.behaviors import ButtonBehavior
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.widget import Widget
from kivy.utils import get_color_from_hex, platform

from dsp import LIMITER_CEILING_DB
from engine import Engine

if platform == 'android':
    import platform_android as plat
else:
    import platform_desktop as plat

METER_MIN_DB = -60.0
# Levels are in dBFS at the microphone. A phone mic without automatic gain
# records speech at about -65 to -45 dBFS a metre away, so the gate sits below
# that and only turns room noise down gently (hearing-aid style expansion), and
# the compressor mostly catches close, loud voices such as your own.
PRESETS = {
    'voice':   dict(gainDb=24, clarity=6, gateThreshold=-65, gateRange=-12, gateAttack=4, gateHold=120,
                    gateRelease=200, gateHysteresis=4, highpass=120, lowpass=10000, compThreshold=-35,
                    compRatio=2.5),
    'outdoor': dict(gainDb=20, clarity=6, gateThreshold=-58, gateRange=-15, gateAttack=2, gateHold=60,
                    gateRelease=120, gateHysteresis=6, highpass=160, lowpass=9000, compThreshold=-38,
                    compRatio=3.0),
    'music':   dict(gainDb=18, clarity=2, gateThreshold=-75, gateRange=-6, gateAttack=15, gateHold=250,
                    gateRelease=400, gateHysteresis=2, highpass=50, lowpass=14000, compThreshold=-30,
                    compRatio=1.5),
}
DEFAULTS = {k: float(v) for k, v in PRESETS['voice'].items()}   # first launch = Voice
# Settings saved before version 2 used hidden make-up gain and a hard gate, so
# their numbers mean something else now: those are replaced by their preset.
SETTINGS_VERSION = 2
# key, title, min, max, step, section, hint
SLIDERS = [
    ('gainDb', 'Output gain', -12, 40, 0.5, 'main', ''),
    ('clarity', 'Clarity', 0, 12, 1, 'main',
     'Boosts high pitches, where consonants like s, t and f are. Raise it if speech sounds muffled.'),
    ('gateThreshold', 'Noise gate threshold', -80, -20, 1, 'main',
     'Sounds quieter than this (room noise, hiss) are turned down by the gate range.'),
    ('gateRange', 'Noise gate range', -40, 0, 1, 'main',
     'How far quiet sounds are turned down. Around -12 dB keeps soft voices audible.'),
    ('highpass', 'High-pass', 50, 400, 5, 'adv', ''),
    ('lowpass', 'Low-pass', 2000, 14000, 100, 'adv', ''),
    ('gateAttack', 'Gate attack', 1, 200, 1, 'adv', ''),
    ('gateHold', 'Gate hold', 0, 500, 5, 'adv', ''),
    ('gateRelease', 'Gate release', 20, 1000, 10, 'adv', ''),
    ('gateHysteresis', 'Gate hysteresis', 0, 18, 1, 'adv', ''),
    ('compThreshold', 'Compression threshold', -60, 0, 1, 'adv', ''),
    ('compRatio', 'Compression ratio', 1, 8, 0.1, 'adv', ''),
]
SLIDER_SPEC = {s[0]: s for s in SLIDERS}


def _fmt_gain(v):
    return '%s%.1f dB (%.1f×)' % ('+' if v >= 0 else '', v, 10 ** (v / 20))


FORMAT = {
    'gainDb': _fmt_gain,
    'clarity': lambda v: ('+%d dB' % round(v)) if v > 0 else 'Off',
    'gateThreshold': lambda v: '%d dB' % round(v),
    'gateRange': lambda v: '%d dB' % round(v),
    'gateAttack': lambda v: '%d ms' % round(v),
    'gateHold': lambda v: '%d ms' % round(v),
    'gateRelease': lambda v: '%d ms' % round(v),
    'gateHysteresis': lambda v: '%d dB' % round(v),
    'highpass': lambda v: '%d Hz' % round(v),
    'lowpass': lambda v: '%d Hz' % round(v),
    'compThreshold': lambda v: '%d dB' % round(v),
    'compRatio': lambda v: '%.1f : 1' % v,
}

HEADPHONES_NOTE = ('Plays through headphones only: wired or USB-C give the lowest delay. '
                   'Listening stops the moment headphones are disconnected.')


def snap(key, value):
    _, _, lo, hi, step, _, _ = SLIDER_SPEC[key]
    v = min(hi, max(lo, float(value)))
    v = round(round((v - lo) / step) * step + lo, 6)
    return min(hi, max(lo, v))


def make_meter_texture():
    stops = [(0.0, '#2fbf71'), (0.45, '#7ed957'), (0.74, '#ffd23f'), (0.90, '#ff7a45'), (1.0, '#ff4d4d')]
    w = 256
    buf = bytearray()
    for i in range(w):
        t = i / (w - 1)
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t <= t1:
                a, b = get_color_from_hex(c0), get_color_from_hex(c1)
                f = (t - t0) / (t1 - t0)
                buf += bytes(int(255 * (a[k] + (b[k] - a[k]) * f)) for k in range(3))
                break
    tex = Texture.create(size=(w, 1), colorfmt='rgb')
    tex.blit_buffer(bytes(buf), colorfmt='rgb', bufferfmt='ubyte')
    tex.mag_filter = 'linear'
    return tex


# ------------------------------------------------------------------ widgets
class RootView(FloatLayout):
    pass


class PowerButton(ButtonBehavior, Widget):
    active = BooleanProperty(False)
    label = StringProperty('Start')


class Meter(Widget):
    fill = NumericProperty(0.0)
    peak = NumericProperty(0.0)
    grad = ObjectProperty(None, allownone=True)


class ParamSlider(BoxLayout):
    key = StringProperty('')
    title = StringProperty('')
    display = StringProperty('')
    hint = StringProperty('')
    vmin = NumericProperty(0)
    vmax = NumericProperty(1)
    step = NumericProperty(1)
    value = NumericProperty(0)

    def __init__(self, on_change=None, **kw):
        self._on_change = on_change
        self._quiet = False
        super().__init__(**kw)

    def on_kv_post(self, base_widget):
        s = self.ids.slider
        # Widen first so min never exceeds max while we set the range.
        s.min = min(self.vmin, s.min)
        s.max = max(self.vmax, s.max)
        s.min, s.max, s.step = self.vmin, self.vmax, self.step
        s.value = self.value
        s.bind(value=self._moved)

    def set_value(self, v):
        self._quiet = True
        self.value = v
        self.ids.slider.value = v
        self._quiet = False

    def _moved(self, _slider, v):
        if self._quiet:
            return
        v = snap(self.key, v)
        if v != self.value:
            self.value = v
            if self._on_change:
                self._on_change(self.key, v)


class Toast(BoxLayout):
    title = StringProperty('')
    body = StringProperty('')
    kind = StringProperty('info')
    _timer = None

    def show(self, title, body, kind='info', seconds=0.0):
        self.title, self.body, self.kind = title, body, kind
        Animation.cancel_all(self)
        Animation(opacity=1, d=0.2).start(self)
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if seconds > 0:
            self._timer = Clock.schedule_once(lambda *_: self.hide(), seconds)

    def hide(self):
        Animation.cancel_all(self)
        Animation(opacity=0, d=0.2).start(self)

    def on_touch_down(self, touch):
        if self.opacity > 0.5 and self.collide_point(*touch.pos):
            self.hide()
            return True
        return False


# --------------------------------------------------------------------- app
class ClearListenApp(App):
    title = 'Clear Listen'
    icon = 'icon.png'

    run_state = StringProperty('idle')
    preset = StringProperty('voice')
    mic = StringProperty('phone')
    enhance = BooleanProperty(True)          # phone's own speech processing
    status_text = StringProperty('Idle')
    status_kind = StringProperty('')
    headphones_note = StringProperty(HEADPHONES_NOTE)
    retry_text = StringProperty('Microphone access is required.')
    retry_settings = BooleanProperty(False)
    fb_detail = StringProperty('Output muted to protect your hearing.')
    adv_open = BooleanProperty(False)
    reset_armed = BooleanProperty(False)     # first tap on Reset done, waiting for the second
    limit_on = BooleanProperty(False)
    in_fill = NumericProperty(0.0)
    in_peak = NumericProperty(0.0)
    in_db = StringProperty('—')
    out_fill = NumericProperty(0.0)
    out_peak = NumericProperty(0.0)
    out_db = StringProperty('—')
    meter_texture = ObjectProperty(None, allownone=True)

    # -------------------------------------------------------------- build
    def build(self):
        Window.clearcolor = get_color_from_hex('#0b0e12')
        if platform not in ('android', 'ios'):
            Window.size = (420, 880)
        self.meter_texture = make_meter_texture()
        self.params = dict(DEFAULTS)
        self._store = os.path.join(self.user_data_dir, 'clearlisten.json')
        self._load()

        root = RootView()
        self.root_view = root
        ids = root.ids
        self.sliders = {}
        for key, title, lo, hi, step, section, hint in SLIDERS:
            w = ParamSlider(on_change=self.on_slider, key=key, title=title, vmin=lo, vmax=hi,
                            step=step, value=self.params[key], hint=hint,
                            display=FORMAT[key](self.params[key]))
            (ids.controls_card if section == 'main' else ids.adv_body).add_widget(w)
            self.sliders[key] = w

        # Widgets shown/hidden by removing them from the tree (keep strong refs).
        self._w = {k: ids[k].__self__ for k in ('column', 'retry_bar', 'stage', 'fb_banner',
                                                 'output_card', 'adv_card', 'adv_body', 'toast')}
        self._anchor = {'retry_bar': 'stage', 'fb_banner': 'output_card'}
        self._show('retry_bar', False)
        self._show('fb_banner', False)
        self._w['adv_card'].remove_widget(self._w['adv_body'])

        self.engine = Engine(plat.create_audio_io, self.params, mic=self.mic, enhance=self.enhance)

        self._fb_strikes = 0
        self._fb_last = 0.0
        self._limit_ms = 0.0
        self._starting = False
        self._reset_timer = None
        self._reset_meters()
        self._last_tick = time.monotonic()
        Clock.schedule_interval(self._tick, 1 / 30)
        return root

    # ---------------------------------------------------------- helpers
    def _show(self, name, visible):
        w, col = self._w[name], self._w['column']
        if visible and w.parent is None:
            anchor = self._w[self._anchor[name]]
            col.add_widget(w, index=col.children.index(anchor) + 1)
        elif not visible and w.parent is not None:
            col.remove_widget(w)

    def set_status(self, text, kind=''):
        self.status_text, self.status_kind = text, kind

    def show_retry(self, on, text=None, settings=False):
        if text:
            self.retry_text = text
        self.retry_settings = settings
        self._show('retry_bar', on)

    def toast(self, title, body, kind='info', ms=0):
        self._w['toast'].show(title, body, kind, ms / 1000.0)

    def on_adv_open(self, _app, is_open):
        card, body = self._w['adv_card'], self._w['adv_body']
        if is_open and body.parent is None:
            card.add_widget(body)
        elif not is_open and body.parent is not None:
            card.remove_widget(body)

    # ------------------------------------------------------- persistence
    def _save(self):
        try:
            data = dict(self.params, preset=self.preset, mic=self.mic, enhance=self.enhance,
                        version=SETTINGS_VERSION)
            with open(self._store, 'w') as f:
                json.dump(data, f)
        except OSError:
            pass

    def _load(self):
        try:
            with open(self._store) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        if data.get('mic') in ('phone', 'headset'):
            self.mic = data['mic']
        if isinstance(data.get('enhance'), bool):
            self.enhance = data['enhance']
        if data.get('version') != SETTINGS_VERSION:
            name = data.get('preset') if data.get('preset') in PRESETS else 'voice'
            for key, v in PRESETS[name].items():
                self.params[key] = snap(key, v)
            self.preset = name
            return
        for key in DEFAULTS:
            v = data.get(key)
            if isinstance(v, (int, float)) and math.isfinite(v):
                self.params[key] = snap(key, v)
        if data.get('preset') in ('voice', 'outdoor', 'music', 'custom'):
            self.preset = data['preset']

    # ---------------------------------------------------------- controls
    def on_slider(self, key, value):
        self.params[key] = value
        self.sliders[key].display = FORMAT[key](value)
        self.engine.set_params(self.params)
        if self.preset != 'custom':
            self.preset = 'custom'
        self._save()

    RESET_CONFIRM_S = 4.0

    def on_reset(self):
        """Factory reset, on a second tap within RESET_CONFIRM_S seconds."""
        if self._reset_timer is not None:
            self._reset_timer.cancel()
            self._reset_timer = None
        if not self.reset_armed:
            self.reset_armed = True
            self._reset_timer = Clock.schedule_once(self._disarm_reset, self.RESET_CONFIRM_S)
            return
        self.reset_armed = False
        self.choose_preset('voice')          # every slider back to the Voice values
        self.choose_mic('phone')
        self.choose_enhance(True)
        self.toast('Factory settings restored',
                   'Voice preset, phone microphone, speech enhancement on.', 'info', 5000)

    def _disarm_reset(self, *_):
        self._reset_timer = None
        self.reset_armed = False

    def choose_enhance(self, on):
        self.enhance = bool(on)
        self.engine.set_enhance(self.enhance)
        self._save()

    def choose_mic(self, name):
        self.mic = name
        self.engine.set_mic(name)
        self._save()

    def choose_preset(self, name):
        if name == 'custom':
            self.preset = 'custom'
            self._save()
            return
        for key, v in PRESETS[name].items():
            v = snap(key, v)
            self.params[key] = v
            self.sliders[key].set_value(v)
            self.sliders[key].display = FORMAT[key](v)
        self.preset = name
        self.engine.set_params(self.params)
        self._save()

    # ------------------------------------------------------- power/retry
    def on_power(self):
        st = self.engine.state
        if st in ('starting', 'stopping') or self._starting:
            return
        if st == 'idle':
            self._start()
        else:
            self.engine.stop('user')

    def on_retry(self):
        if self.engine.state != 'idle':
            return
        self.show_retry(False)
        self.set_status('Retrying…')
        self._start()

    def on_open_settings(self):
        plat.open_app_settings()

    def _start(self):
        self._starting = True
        self.set_status('Starting…')
        self.show_retry(False)
        self._show('fb_banner', False)
        self._fb_strikes = 0
        plat.request_mic_permission(self._on_permission)

    def _on_permission(self, granted):
        self._starting = False
        if granted:
            self.engine.start()
        else:
            self._start_error('permission', '')

    def _start_error(self, kind, msg):
        if kind == 'permission':
            title, detail = 'Microphone permission denied', plat.permission_hint()
            self.show_retry(True, 'Microphone access denied — grant permission, then retry.',
                            settings=platform == 'android')
        elif kind == 'no_device':
            title, detail = 'No microphone detected', 'Connect a microphone and retry.'
            self.show_retry(True, 'No microphone detected.')
        elif kind == 'no_headphones':
            title = 'Plug in headphones'
            detail = ('Clear Listen only plays through headphones. Connect wired, USB-C or '
                      'Bluetooth headphones, then press Start.')
            self.show_retry(True, 'Headphones not connected.')
            self.toast(title, detail, 'info', 7000)
            self.set_status('Idle — no headphones', 'warn')
            return
        elif kind == 'busy':
            title, detail = 'Microphone unavailable', 'Another app may be using it. Close other apps and retry.'
            self.show_retry(True, 'Microphone is in use by another app.')
        elif kind == 'unsupported':
            title, detail = 'Audio not supported', msg or 'This device does not support the required audio format.'
            self.show_retry(True, 'Audio format unsupported.')
        else:
            title, detail = 'Could not start listening', msg or 'Unknown error.'
            self.show_retry(True, 'Could not start the microphone. Tap retry.')
        self.toast(title, detail, 'error', 9000)
        self.set_status('Idle — error', 'error')

    # ---------------------------------------------------------- feedback
    def _on_feedback(self, hz):
        now = time.monotonic()
        if now - self._fb_last > 15:
            self._fb_strikes = 0
        self._fb_last = now
        self._fb_strikes += 1
        where = ('%.1f kHz' % (hz / 1000)) if hz >= 1000 else ('%d Hz' % round(hz))
        detail = 'Runaway feedback near %s. Output muted to protect your hearing.' % where
        if self._fb_strikes >= 2:
            detail += (' If it keeps happening, lower the gain, keep the phone away from the '
                       'headphones, or use closed-back headphones.')
        self.fb_detail = detail
        self._show('fb_banner', True)
        self.set_status('Feedback — muted', 'error')
        plat.vibrate([40, 60, 40])

    def on_fb_resume(self):
        self.engine.resume()
        self._show('fb_banner', False)
        if self.engine.is_live:
            self.set_status('Listening', 'ok')

    # ------------------------------------------------------------ events
    def _handle(self, ev):
        kind = ev[0]
        if kind == 'started':
            self.set_status('Listening', 'ok')
            plat.keep_screen_on(True)
        elif kind == 'start_failed':
            self._start_error(ev[1], ev[2])
        elif kind == 'feedback':
            self._on_feedback(ev[1])
        elif kind == 'recovering':
            self.set_status('Microphone interrupted — restoring…', 'warn')
        elif kind == 'recovered':
            if self.engine.state == 'ducked':
                self.set_status('Feedback — muted', 'error')
            else:
                self.set_status('Listening', 'ok')
        elif kind == 'error':
            self.toast('Audio error', ev[1], 'error', 9000)
        elif kind == 'stopped':
            plat.keep_screen_on(False)
            self._reset_meters()
            reason = ev[1]
            if reason in ('user', 'pause'):
                self.set_status('Idle')
                self._show('fb_banner', False)
            elif reason == 'lost':
                self._show('fb_banner', False)
                self.set_status('Microphone lost — tap retry', 'error')
                self.show_retry(True, 'Microphone was interrupted. Tap retry to resume.')
            elif reason == 'headphones_lost':
                self._show('fb_banner', False)
                self.set_status('Idle — headphones disconnected', 'warn')
                self.toast('Headphones disconnected',
                           'Listening stopped so nothing plays through the speaker. '
                           'Reconnect your headphones, then press Start.',
                           'info', 8000)

    # ------------------------------------------------------------ meters
    def _reset_meters(self):
        self._m = {k: dict(rms=-100.0, peak=-100.0, hold=-100.0, age=0.0) for k in ('in', 'out')}
        self.in_fill = self.in_peak = self.out_fill = self.out_peak = 0.0
        self.in_db = self.out_db = '—'
        self.limit_on = False
        self._limit_ms = 0.0

    @staticmethod
    def _pct(db):
        return min(1.0, max(0.0, (db - METER_MIN_DB) / -METER_MIN_DB))

    def _meter(self, kind, rms_db, peak_db, dt_ms):
        s = self._m[kind]
        a = 0.55 ** (dt_ms / 16.7)
        s['rms'] = s['rms'] * a + rms_db * (1 - a)
        s['peak'] = peak_db
        if peak_db > s['hold']:
            s['hold'], s['age'] = peak_db, 0.0
        else:
            s['age'] += dt_ms
            if s['age'] > 900:
                s['hold'] -= dt_ms * 0.03
        shown = max(s['rms'], s['peak'])
        setattr(self, kind + '_fill', self._pct(s['rms']))
        setattr(self, kind + '_peak', self._pct(s['hold']))
        setattr(self, kind + '_db', '—' if shown <= METER_MIN_DB else '%d dB' % round(shown))

    def _tick(self, _dt):
        now = time.monotonic()
        dt_ms = min(120.0, (now - self._last_tick) * 1000)
        self._last_tick = now
        while True:
            try:
                ev = self.engine.events.get_nowait()
            except Exception:
                break
            self._handle(ev)
        self.run_state = self.engine.state
        if not self.engine.is_live:
            return
        m = self.engine.take_meters()
        if m:
            self._meter('in', m[0], m[1], dt_ms)
            self._meter('out', m[2], m[3], dt_ms)
            if m[3] > LIMITER_CEILING_DB - 0.5:
                self._limit_ms = 800.0
        self._limit_ms = max(0.0, self._limit_ms - dt_ms)
        self.limit_on = self._limit_ms > 0

    # --------------------------------------------------------- lifecycle
    def on_pause(self):
        # Like the web version's pagehide handler: stop when backgrounded.
        self.engine.stop('pause')
        return True

    def on_stop(self):
        self.engine.stop('pause')
        self.engine.join(1.0)


if __name__ == '__main__':
    ClearListenApp().run()
