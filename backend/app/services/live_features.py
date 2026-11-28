"""Which features the doorway camera (ATT) runs in Live mode: the "ATT features" ticks on the Home page.

Each feature is one pipeline stage (backend/pipeline.json). An unticked feature's stage is skipped from the next frame
on. Face recognition and anti-spoofing cannot be turned off (without the liveness check a photo or a phone screen
could be checked in). The choice is kept by the backend, so every page sees the same ticks; a
backend restart goes back to the defaults. Thresholds are the ones saved in the weights (no controls here).
"""
import threading

# key: (stage name, label, hint, on by default, locked)
FEATURES = {
    "face_recognition": ("recognize", "Face recognition", "Who is it? Always on.", True, True),
    "anti_spoofing": ("liveness", "Anti-spoofing", "Real face or a photo / phone screen? Always on.", True, True),
    "emotion": ("emotion", "Emotion", "Facial expression of each face.", False, False),
    "glasses_detection": ("glasses_detection", "Glasses detection", "Check for glasses on each face.", False, False),
    "mask_detection": ("mask_detection", "Face mask", "Is each face wearing a mask? (colour rule)", False, False),
    "gesture": ("gesture", "Gesture", "Hand gesture of each hand.", False, False),
}

_lock = threading.Lock()
_enabled = {key for key, f in FEATURES.items() if f[3]}


def enabled():
    """Keys of the features that are on, in the order above."""
    with _lock:
        return [key for key in FEATURES if key in _enabled]


def disabled_stages():
    on = set(enabled())
    return {f[0] for key, f in FEATURES.items() if key not in on}


def select(keys):
    """Turn on exactly these features (the locked ones stay on). Unknown keys raise ValueError."""
    keys = set(keys)
    unknown = sorted(keys - set(FEATURES))
    if unknown:
        raise ValueError(f"Unknown feature(s): {', '.join(unknown)}")
    with _lock:
        _enabled.clear()
        _enabled.update(keys | {key for key, f in FEATURES.items() if f[4]})
    return describe()


def reset():
    select(key for key, f in FEATURES.items() if f[3])


def describe():
    on = set(enabled())
    return [{"key": key, "label": label, "hint": hint, "on": key in on, "locked": locked}
            for key, (_, label, hint, _, locked) in FEATURES.items()]
