[app]
title = Clear Listen
package.name = clearlisten
# Change this to a domain you own before sharing the app anywhere: the
# package id (org.example.clearlisten) can't be changed later on Google Play.
package.domain = org.example
source.dir = .
source.include_exts = py,kv,png,json
source.exclude_dirs = tests,bin,.buildozer,__pycache__,.venv-build,.venv-desktop,.git
version = 1.0.0

# Built by python-for-android v2026.05.09: Python 3.14, Kivy 2.3.1, numpy 2.3,
# pyjnius 1.7. The app code itself only needs Python 3.9+.
requirements = python3,kivy,numpy,pyjnius,android

icon.filename = %(source.dir)s/icon.png
presplash.filename = %(source.dir)s/presplash.png
android.presplash_color = #0b0e12

orientation = portrait
fullscreen = 0

# Headphones only: no MODIFY_AUDIO_SETTINGS (that was for speaker routing).
android.permissions = RECORD_AUDIO, VIBRATE

# Android 14 = API 34 (fine for installing the APK yourself; Google Play
# needs 36). minapi 31 = Android 12, for VibratorManager and BLE headsets.
android.api = 34
android.minapi = 31
# Both ARM CPU types, so one APK installs on 64-bit phones and on phones
# that only run 32-bit apps (many budget phones, even on Android 14).
android.archs = arm64-v8a, armeabi-v7a
android.accept_sdk_license = True
android.allow_backup = True

# Pin the toolchain so a rebuild next month produces the same app:
# python-for-android release v2026.05.09 (the master branch at that commit).
p4a.branch = master
p4a.commit = 58d21141f17c889bf8585f5665921d72028f8831

[buildozer]
log_level = 2
warn_on_root = 1
