"""Android glue (python-for-android + pyjnius).

Microphone in / headphones out through AudioRecord / AudioTrack in 32-bit
float, plus permissions, keep-screen-on and haptics.

Headphones only. Three layers keep sound off the phone speaker:
1. open() refuses to start unless a headphone-type output is connected.
2. ACTION_AUDIO_BECOMING_NOISY (sent by Android *before* it reroutes media
   to the speaker when headphones go away) flips a flag that output_safe()
   reports on the very next block.
3. output_safe() also checks where the AudioTrack is actually routed before
   every block is written. close() pauses and flushes, so nothing queued
   is played afterwards.

Notes on pyjnius:
* All Java classes are looked up here, at import time, on the main thread.
  A native thread can't see app classes through FindClass, and lookups are
  cached, so the audio thread only ever uses classes resolved here. The
  broadcast receiver is also created on the main thread (in __init__).
* AudioRecord.read / AudioTrack.write are overloaded for byte[], short[] and
  float[]. pyjnius 1.7 scores a list of Python floats the same for short[]
  and float[] and breaks the tie by picking short[], which a FLOAT stream
  rejects (ERROR_INVALID_OPERATION on every call). So the float[] overloads
  are bound by their exact JNI signatures (_FloatRecord / _FloatTrack) and
  never go through overload resolution. pyjnius copies the Java array back
  into the list after read(). It releases the GIL during Java calls, so a
  blocking read doesn't stall the UI.
* Every thread that touched Java must call jnius.detach() before it ends.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from jnius import (JavaClass, JavaException, JavaMethod, MetaJavaClass, PythonJavaClass, autoclass,
                   cast, detach, java_method)

from android.permissions import Permission, check_permission, request_permissions  # type: ignore
from android.runnable import run_on_ui_thread  # type: ignore
from kivy.clock import mainthread

from engine import AudioError

PythonActivity = autoclass('org.kivy.android.PythonActivity')
GenericBroadcastReceiver = autoclass('org.kivy.android.GenericBroadcastReceiver')
Context = autoclass('android.content.Context')
Intent = autoclass('android.content.Intent')
IntentFilter = autoclass('android.content.IntentFilter')
Uri = autoclass('android.net.Uri')
Settings = autoclass('android.provider.Settings')
Process = autoclass('android.os.Process')
VibrationEffect = autoclass('android.os.VibrationEffect')
LayoutParams = autoclass('android.view.WindowManager$LayoutParams')

AudioManager = autoclass('android.media.AudioManager')
AudioDeviceInfo = autoclass('android.media.AudioDeviceInfo')
AudioFormat = autoclass('android.media.AudioFormat')
AudioFormatBuilder = autoclass('android.media.AudioFormat$Builder')
AudioAttributes = autoclass('android.media.AudioAttributes')
AudioAttributesBuilder = autoclass('android.media.AudioAttributes$Builder')
AudioRecord = autoclass('android.media.AudioRecord')
AudioRecordBuilder = autoclass('android.media.AudioRecord$Builder')
AudioTrack = autoclass('android.media.AudioTrack')
AudioTrackBuilder = autoclass('android.media.AudioTrack$Builder')
AudioSource = autoclass('android.media.MediaRecorder$AudioSource')
NoiseSuppressor = autoclass('android.media.audiofx.NoiseSuppressor')
AutomaticGainControl = autoclass('android.media.audiofx.AutomaticGainControl')


# pyjnius registers every class under (Java name, classparams), and autoclass()
# (which also wraps objects Java hands back, e.g. AudioRecord.Builder.build())
# looks up classparams (True, True). These two views use their own key so they
# never replace the full AudioRecord/AudioTrack classes; use them via cast().
_VIEW = ('clearlisten-float-view',)


class _FloatRecord(JavaClass, metaclass=MetaJavaClass, classparams=_VIEW):
    """AudioRecord with only read(float[], offset, size, mode) bound."""
    __javaclass__ = 'android/media/AudioRecord'
    read = JavaMethod('([FIII)I')


class _FloatTrack(JavaClass, metaclass=MetaJavaClass, classparams=_VIEW):
    """AudioTrack with only write(float[], offset, size, mode) bound."""
    __javaclass__ = 'android/media/AudioTrack'
    write = JavaMethod('([FIII)I')


# Outputs we accept. Android can't tell a Bluetooth headset from a Bluetooth
# speaker (both are A2DP), or a USB headphone DAC from a USB speaker.
HEADPHONE_TYPES = {
    AudioDeviceInfo.TYPE_WIRED_HEADSET,
    AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
    AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
    AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
    AudioDeviceInfo.TYPE_USB_HEADSET,
    AudioDeviceInfo.TYPE_USB_DEVICE,
    AudioDeviceInfo.TYPE_HEARING_AID,
    AudioDeviceInfo.TYPE_BLE_HEADSET,
}
# Microphones for the 'phone' and 'headset' choices. A Bluetooth headset's mic
# would need a phone-call (SCO) link, so with Bluetooth the phone mic is used.
PHONE_MIC_TYPES = {AudioDeviceInfo.TYPE_BUILTIN_MIC}
HEADSET_MIC_TYPES = {
    AudioDeviceInfo.TYPE_WIRED_HEADSET,
    AudioDeviceInfo.TYPE_USB_HEADSET,
    AudioDeviceInfo.TYPE_USB_DEVICE,
}
GRANTED = 0  # PackageManager.PERMISSION_GRANTED


def _activity():
    return PythonActivity.mActivity


def _java_kind(e: Exception) -> str:
    name = getattr(e, 'classname', '') or ''
    if 'SecurityException' in name:
        return 'permission'
    if 'UnsupportedOperationException' in name or 'IllegalArgumentException' in name:
        return 'unsupported'
    return 'other'


class _NoisyCallback(PythonJavaClass):
    """Receives ACTION_AUDIO_BECOMING_NOISY (headphones about to disappear)."""
    __javainterfaces__ = ['org/kivy/android/GenericBroadcastReceiverCallback']
    __javacontext__ = 'app'

    def __init__(self, on_noisy):
        self._on_noisy = on_noisy
        PythonJavaClass.__init__(self)

    @java_method('(Landroid/content/Context;Landroid/content/Intent;)V')
    def onReceive(self, context, intent):
        self._on_noisy()


class AndroidAudioIO:
    def __init__(self):
        # Runs on the UI thread (Engine.start), so app classes resolve here.
        act = _activity()
        self._act = act
        self._am = cast('android.media.AudioManager', act.getSystemService(Context.AUDIO_SERVICE))
        rate = self._am.getProperty(AudioManager.PROPERTY_OUTPUT_SAMPLE_RATE)
        try:
            self.sample_rate = int(rate) if rate else 48000
        except ValueError:
            self.sample_rate = 48000
        unprocessed = self._am.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED)
        self._has_unprocessed = unprocessed == 'true'
        self._rec = None
        self._track = None
        self._rec_f = None      # _FloatRecord view of _rec (read only)
        self._track_f = None    # _FloatTrack view of _track (write only)
        self._fx = []
        self._block = 0
        self._inbuf = []
        self._written = 0
        self._writes = 0
        self._noisy = False
        self._mic_pref = 'phone'
        self._enhance = True        # phone's own speech processing (call path)
        self.enhanced = False       # whether the open recorder actually uses it

        self._noisy_cb = _NoisyCallback(self._on_noisy)
        self._receiver = GenericBroadcastReceiver(self._noisy_cb)
        self._receiver_on = False
        noisy = IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY)
        try:
            try:
                # Android 13+: say explicitly that other apps can't send to it
                # (system broadcasts like this one are still delivered).
                act.registerReceiver(self._receiver, noisy, Context.RECEIVER_NOT_EXPORTED)
            except (AttributeError, JavaException):
                act.registerReceiver(self._receiver, noisy)
            self._receiver_on = True
        except JavaException:
            pass        # output_safe() and the device poll still protect us

    def _on_noisy(self):
        self._noisy = True

    # ---------------------------------------------------------- thread hooks
    def thread_start(self):
        try:
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
        except JavaException:
            pass

    def thread_exit(self):
        if self._receiver_on:
            try:
                self._act.unregisterReceiver(self._receiver)
            except JavaException:
                pass
            self._receiver_on = False
        detach()

    # ------------------------------------------------------------ open/close
    def open(self, block: int):
        self.close()
        if self._act.checkSelfPermission('android.permission.RECORD_AUDIO') != GRANTED:
            raise AudioError('permission', 'Microphone permission not granted')
        if self.headphones_connected() is False:
            raise AudioError('no_headphones', 'No headphones connected')
        self._noisy = False
        fs = self.sample_rate
        enc = AudioFormat.ENCODING_PCM_FLOAT
        plain = AudioSource.UNPROCESSED if self._has_unprocessed else AudioSource.VOICE_RECOGNITION
        # Speech enhancement records through the voice-call path, where the
        # phone maker's noise suppression and level control are tuned for
        # speech. If the phone won't open it, fall back to the plain mic.
        sources = ([AudioSource.VOICE_COMMUNICATION] if self._enhance else []) + [plain]
        try:
            min_in = AudioRecord.getMinBufferSize(fs, AudioFormat.CHANNEL_IN_MONO, enc)
            if min_in <= 0:
                raise AudioError('unsupported', 'Float capture is not supported at %d Hz' % fs)
            fmt_in = (AudioFormatBuilder().setEncoding(enc).setSampleRate(fs)
                      .setChannelMask(AudioFormat.CHANNEL_IN_MONO).build())
            failure = 'The microphone could not be opened'
            for source in sources:
                try:
                    rec = (AudioRecordBuilder().setAudioSource(source).setAudioFormat(fmt_in)
                           .setBufferSizeInBytes(max(min_in * 2, block * 4 * 4)).build())
                except JavaException as e:
                    # The format was already checked above, so a failure here
                    # almost always means the microphone couldn't be opened.
                    if 'SecurityException' in (getattr(e, 'classname', '') or ''):
                        raise AudioError('permission', str(e))
                    failure = str(e)
                    continue
                if rec.getState() != AudioRecord.STATE_INITIALIZED:
                    try:
                        rec.release()
                    except JavaException:
                        pass
                    continue
                self._rec = rec
                self.enhanced = source != plain
                break
            if self._rec is None:
                raise AudioError('busy', failure)
            self._set_effects(self._rec.getAudioSessionId())
            self._apply_mic(self._rec)

            min_out = AudioTrack.getMinBufferSize(fs, AudioFormat.CHANNEL_OUT_MONO, enc)
            if min_out <= 0:
                raise AudioError('unsupported', 'Float playback is not supported at %d Hz' % fs)
            fmt_out = (AudioFormatBuilder().setEncoding(enc).setSampleRate(fs)
                       .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            attrs = (AudioAttributesBuilder().setUsage(AudioAttributes.USAGE_MEDIA)
                     .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            self._track = (AudioTrackBuilder().setAudioAttributes(attrs).setAudioFormat(fmt_out)
                           .setBufferSizeInBytes(max(min_out, block * 4 * 4))
                           .setTransferMode(AudioTrack.MODE_STREAM)
                           .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                           .build())
            if self._track.getState() != AudioTrack.STATE_INITIALIZED:
                raise AudioError('other', 'Audio output could not be opened')
            try:
                self._track.setBufferSizeInFrames(block * 3)   # keep output latency low
            except JavaException:
                pass

            self._rec.startRecording()
            if self._rec.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING:
                raise AudioError('busy', 'The microphone is in use by another app')
            self._track.play()
            self._rec_f = cast(_FloatRecord, self._rec)
            self._track_f = cast(_FloatTrack, self._track)
        except AudioError:
            self.close()
            raise
        except JavaException as e:
            self.close()
            raise AudioError(_java_kind(e), str(e))

        self._block = block
        self._inbuf = [0.0] * block
        self._written = 0
        self._writes = 0
        self.write(np.zeros(block))     # one block of cushion against underruns
        if not self.output_safe():      # routed somewhere other than headphones
            kind = self._routed_type()
            self.close()
            raise AudioError('no_headphones',
                             'Output is routed to device type %s, not headphones' % kind)

    def close(self):
        self._rec_f = None
        self._track_f = None
        for fx in self._fx:
            try:
                fx.release()
            except JavaException:
                pass
        self._fx = []
        if self._rec is not None:
            try:
                self._rec.stop()
            except JavaException:
                pass
            try:
                self._rec.release()
            except JavaException:
                pass
            self._rec = None
        if self._track is not None:
            # pause() + flush() drops queued audio; stop() would play it out,
            # which after an unplug would come out of the speaker.
            try:
                self._track.pause()
                self._track.flush()
            except JavaException:
                pass
            try:
                self._track.release()
            except JavaException:
                pass
            self._track = None

    # ------------------------------------------------------------- streaming
    def read(self) -> np.ndarray:
        buf, n, got = self._inbuf, self._block, 0
        try:
            while got < n:
                r = self._rec_f.read(buf, got, n - got, AudioRecord.READ_BLOCKING)
                if r <= 0:
                    raise AudioError('lost', 'AudioRecord.read returned %d' % r)
                got += r
        except JavaException as e:
            raise AudioError('lost', str(e))
        return np.array(buf, dtype=np.float64)

    def write(self, y: np.ndarray):
        data = y.tolist()           # Python floats for the float[] write
        n = len(data)
        try:
            self._writes += 1
            if self._writes % 8 == 0:
                # Drop a block if output has drifted more than ~6 blocks behind.
                # The head position is a 32-bit counter that wraps (after
                # ~12 h at 48 kHz), so compare modulo 2**32.
                queued = (self._written - self._track.getPlaybackHeadPosition()) & 0xFFFFFFFF
                if queued > self._block * 6:
                    return
            r = self._track_f.write(data, 0, n, AudioTrack.WRITE_BLOCKING, pass_by_reference=False)
        except JavaException as e:
            raise AudioError('lost', str(e))
        if r < 0:
            raise AudioError('lost', 'AudioTrack.write returned %d' % r)
        self._written += r

    def output_safe(self) -> bool:
        """False as soon as headphones are going away or output is routed elsewhere."""
        if self._noisy:
            return False
        track = self._track
        if track is None:
            return False
        try:
            dev = track.getRoutedDevice()
        except JavaException:
            return True     # unknown: the 100 ms device poll is the backstop
        if dev is None:
            return True     # not routed yet (first blocks after play())
        return dev.getType() in HEADPHONE_TYPES

    # --------------------------------------------------------------- helpers
    def _routed_type(self):
        try:
            dev = self._track.getRoutedDevice() if self._track is not None else None
            return dev.getType() if dev is not None else None
        except JavaException:
            return None

    def set_mic_pref(self, pref: str):
        """'phone' or 'headset'. Applies now if recording, else at the next open()."""
        self._mic_pref = pref
        rec = self._rec
        if rec is not None:
            self._apply_mic(rec)

    def _apply_mic(self, rec):
        # With a wired headset plugged in, Android records from its mic by
        # default, which sits under the chin and picks up the wearer's own
        # voice. Ask for the chosen mic; None lets Android pick (e.g. no
        # headset mic present).
        wanted = PHONE_MIC_TYPES if self._mic_pref == 'phone' else HEADSET_MIC_TYPES
        try:
            devices = self._am.getDevices(AudioManager.GET_DEVICES_INPUTS)
            dev = next((d for d in devices if d.getType() in wanted), None)
            rec.setPreferredDevice(dev)
        except JavaException:
            pass

    def headphones_connected(self) -> Optional[bool]:
        try:
            devices = self._am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
            return any(d.getType() in HEADPHONE_TYPES for d in devices)
        except JavaException:
            return None

    def set_enhance(self, on: bool):
        """Phone's speech processing on/off. Takes effect at the next open()."""
        self._enhance = bool(on)

    def _set_effects(self, session: int):
        # Noise suppression and automatic gain follow the speech enhancement
        # setting: on with it, off for the plain microphone (no echo
        # canceller is added: headphones only).
        for cls in (NoiseSuppressor, AutomaticGainControl):
            try:
                if not cls.isAvailable():
                    continue
                fx = cls.create(session)
                if fx is None:
                    continue
                fx.setEnabled(self.enhanced)
                self._fx.append(fx)
            except JavaException:
                pass


# ---------------------------------------------------------------- app helpers
def create_audio_io():
    return AndroidAudioIO()


def request_mic_permission(callback: Callable[[bool], None]):
    if check_permission(Permission.RECORD_AUDIO):
        callback(True)
        return

    @mainthread
    def deliver(ok):
        callback(ok)

    def on_result(permissions, grants):
        deliver(bool(grants) and all(grants))

    request_permissions([Permission.RECORD_AUDIO], on_result)


def permission_hint() -> str:
    return 'Tap Settings, then Permissions > Microphone > Allow, and come back to retry.'


def open_app_settings():
    try:
        act = _activity()
        intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts('package', act.getPackageName(), None))
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        act.startActivity(intent)
    except JavaException:
        pass


@run_on_ui_thread
def keep_screen_on(on: bool):
    window = _activity().getWindow()
    if on:
        window.addFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
    else:
        window.clearFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)


def vibrate(pattern_ms):
    try:
        vm = cast('android.os.VibratorManager',
                  _activity().getSystemService(Context.VIBRATOR_MANAGER_SERVICE))
        v = vm.getDefaultVibrator()
        if v.hasVibrator():
            # Android waveforms start with an "off" segment.
            v.vibrate(VibrationEffect.createWaveform([0] + [int(t) for t in pattern_ms], -1))
    except JavaException:
        pass
