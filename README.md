# Clear Listen for Android (Python)

A Python port of the Clear Listen web hearing amplifier: Kivy UI, numpy DSP, and Android's
AudioRecord/AudioTrack through pyjnius. Packaged as an APK with Buildozer.

**Headphones only.** There is no speaker mode. The app won't start without headphones and stops
the moment they're disconnected, so nothing is ever amplified through the phone's speaker.

Needs Android 12 or later. The APK works on both 64-bit (arm64-v8a) phones and phones that
only run 32-bit apps (armeabi-v7a).

## Files

| File | What it does |
|---|---|
| `main.py` | App, UI logic, presets, persistence, meters |
| `clearlisten.kv` | Layout and styling (dark theme from the original) |
| `engine.py` | Audio thread, start/stop/recovery, headphone guard, feedback mute |
| `dsp.py` | Gate → high-pass → low-pass → clarity → compressor → gain → limiter, plus the howl detector |
| `platform_android.py` | Mic/headphone I/O, unplug detection, permission, keep-screen-on, vibration |
| `platform_desktop.py` | Stand-in so you can run the app on a Mac or PC |
| `tests/test_dsp.py` | DSP and engine tests |
| `buildozer.spec` | Android build settings |
| `mac.sh` | One-command setup, test, desktop run, build and install on macOS |
| `icon.png`, `presplash.png` | App icon (512×512) and launch screen |

## Build the APK on a Mac

You need [Homebrew](https://brew.sh) and about 10 GB of free disk space. In Terminal, from this folder:

```bash
chmod +x mac.sh
./mac.sh setup     # Command Line Tools, Homebrew packages, JDK 17, Buildozer (once)
./mac.sh build     # runs the tests, then builds bin/clearlisten-1.0.0-arm64-v8a_armeabi-v7a-debug.apk
```

The first build downloads the Android SDK and NDK and compiles Python, Kivy and numpy for the
phone: expect 20–40 minutes. Later builds take a minute or two. The full log is in `build.log`.
If `./mac.sh setup` stops to install Apple's Command Line Tools, run it again when that finishes.

### Put it on the phone

**With a USB cable** (quickest for testing):

1. On the phone: Settings › About phone › tap *Build number* 7 times, then
   Settings › System › Developer options › turn on *USB debugging*.
2. Connect the phone, accept the "Allow USB debugging?" prompt, then:

```bash
./mac.sh install   # installs, starts the app and shows its log (Ctrl+C to stop)
```

**Without a cable:** copy the `.apk` from `bin/` to the phone (Google Drive, email, USB stick),
open it there and allow *Install unknown apps* for the app you opened it with.

## Try it on the Mac first

```bash
./mac.sh desktop
```

Plug in headphones first. macOS asks for microphone access the first time: allow it for Terminal
(System Settings › Privacy & Security › Microphone if you missed the prompt, then restart Terminal).
If the default output is the built-in speakers, the app refuses to start, just as on the phone.

## How the headphone guard works

1. **Before starting:** the app checks that a headphone-type output is connected, and after
   opening the stream that audio is actually routed to it.
2. **On unplug:** Android sends *audio becoming noisy* before it moves sound to the speaker. The
   app stops before writing its next block (≈5 ms), and drops any audio already queued.
3. **Every block:** it checks where the output is routed; anything other than headphones stops it.
4. **Every 100 ms:** a device check as a backstop.
5. **After a glitch:** if the microphone stream drops, it's reopened up to 3 times, but never
   without headphones.

Accepted outputs: wired headphones/headsets, USB-C headsets and headphone adapters, Bluetooth
headphones (classic and LE Audio) and hearing aids. Android reports Bluetooth speakers and USB
speakers the same way as headphones, so the app can't tell them apart: don't use those.

## Other safety features

* A true peak limiter with a hard −6 dBFS ceiling. The output gain slider is the only gain in the
  chain (no hidden make-up gain) and is capped at +40 dB.
* The howl detector stays on: if sustained feedback builds up (for example open headphones close
  to the phone at high gain), output is muted until you tap **Resume**. To turn it off, set
  `FEEDBACK_GUARD = False` in `engine.py`.
* The screen stays on while listening. Audio stops when the app goes to the background or the
  screen is locked, like the web page.

## How it maps to the web version

* **Feedback thresholds**: same values as the original.
* **Microphone**: the **Microphone** setting picks the phone's own mic (default) or the mic on
  wired/USB-C headphones. With **Speech enhancement** on (default) the app records through the
  voice-call path (`VOICE_COMMUNICATION`) with the phone's noise suppression and automatic gain
  enabled, falling back to the plain mic if the phone refuses; it adds a little delay. Off uses
  the unprocessed source where the phone has one (otherwise `VOICE_RECOGNITION`), with noise
  suppression and AGC off, as the original did.
* **Retuned for clear speech** (measured; see `tests/test_dsp.py`):
  * No hidden gain. The original's compressor added Web Audio's automatic make-up gain and its
    soft clipper another 6 dB, so the slider showed about a third of the real gain and mic hiss
    was boosted with it. Both are gone; the peak limiter guards the ceiling instead, with no
    distortion below it.
  * The noise gate is a gentle expander: room noise is turned down about 12 dB instead of 40, and
    its threshold (−65 dBFS) sits below normal speech, so soft voices are no longer cut out.
  * A **Clarity** treble shelf (from 2 kHz) brings out consonants; the Voice preset uses +6 dB
    and its low-pass moved from 7.5 to 10 kHz.
  * Presets use more real gain to match (Voice: +24 dB), with compression that mostly catches
    close, loud voices such as your own. Settings saved by older versions are reset to their preset.
* The meter LED reads **LIMIT** (output at the ceiling) instead of CLIP.

## Tests

```bash
./mac.sh test
```

## Good to know

* Latency is roughly 15–30 ms on wired headphones and depends on the phone. Bluetooth adds
  150–250 ms, which makes speech sound echoey; use wired or USB-C headphones if you can.
* Loudness follows the phone's media volume.
* **Reset to factory settings** is at the bottom of the screen. Tap it twice (within 4 seconds) to
  go back to the Voice preset and the phone microphone.
* To keep running with the screen off or the app in the background, add an Android foreground
  service with the `microphone` type.
* Before sharing the app, change `package.domain` in `buildozer.spec` to a domain you own.
  Google Play also needs `android.api = 36`.
* This is an amplifier, not a medical device. Start with low volume.
