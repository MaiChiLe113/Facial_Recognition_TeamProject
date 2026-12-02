"""The registered faces: one owner for every user of them (Features demo, live cameras, the pipeline's recognize stage).

The same enrolment photos the recorded takes on Home are named from. For every student in the database, the images in
`photo_folder` and the `student_card` image are embedded with ml/face_recognition and kept in memory. They are found
under a folder that contains AppliedML/<name>/ and AppliedML/student_card_image/: the mounted Google Drive or a copy
downloaded into the repo (see _enrolment_root); photos uploaded on the Add person page live in data/photos/.
Embeddings and optional eyewear labels are cached on disk (data/raw/face_embeddings.npz). Keys include the photo and
model fingerprints. The backend loads the gallery in the background at startup.

    load_registered(force=False)   embed the photos (returns at once if a load is already running)
    registered_faces()             ({student_id: [embedding, ...]}, {student_id: name}) for the live cameras
    registered(force=False)        the page view: people, skipped photos, load info, error, loading
    roster_changed()               call after POST /api/students: reloads in the background
    attach(engine)                 keep engine.shared["gallery"] (the recognize stage) equal to the loaded faces

Faces in the photos are found with the pipeline's detector (app/pipeline/detector, YuNet with its 5 landmarks) and cut
with ml_models.recognition_crop (aligned on the landmarks), exactly as on a live frame.

Matching (identify_embedding): every student is scored by the cosine similarity to the mean of their photo embeddings
(MATCHING = "centroid"), not to their single closest photo. The closest-photo rule favoured whoever had the most photos:
on the doorway takes Nguyen Hong Minh was taken for Do Trinh Thuan Minh (29 photos) in 41 of 68 frames, and unregistered
faces were named after him. Live cameras also average each face's last embeddings (stages/attendance_cam.Recognize).
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from ..config import DATA_DIR, DRIVE_ROOT, IMAGE_EXT, REPO_DIR, student_file
from ..core.ml_models import crop_face, load_infer, recognition_crop, weights_status
from ..db.queries import list_students

ALIGN_VERSION = 2    # bump when the photo crop or filter changes: invalidates the cached embeddings
# Photos in a member's folder that must not be enrolled:
#   phone-screen spoof photos kept there for anti-spoofing training (same names as ml/anti_spoofing/finetune_team.py):
#   the face on the phone is another member, and it was enrolled under the folder's owner;
#   photos whose face is covered (mask, balaclava), found by the mask detector: a covered face looks like every other
#   covered face, so these pulled the student's mean embedding towards everyone else.
# Before this filter, 16 of Do Trinh Thuan Minh's 35 photos were covered and 4 of Nguyen Hong Minh's were phone faces of
# other members; their mean embeddings had a cosine of 0.94 and most doorway mistakes named one of them.
SPOOF_PHOTO_PREFIXES = ("fake", "1795836404", "1795842868")

MAX_SIDE = 1600      # phone photos are shrunk before the face search
SEARCH_SIDES = (1600, 960, 640, 480)   # a face that fills a close-up is found at a smaller size
MIN_FACE_PX = 24     # smallest face accepted in an enrolment photo (at the search size)
RELAXED_FACE_CONF = 0.5   # enrolment retry when the strict detector (0.8) finds nothing: profiles, masks, hoods
EMBEDDING_CACHE = DATA_DIR / "raw" / "face_embeddings.npz"
# Default face-recognition cosine cutoff (live cameras, Features demo). Calibrated on 214 labelled doorway faces of
# takes 1 and 3, with the aligned crop, mean-embedding matching, the cleaned gallery (SPOOF_PHOTO_PREFIXES, covered
# faces) and the live stage's 5-frame embedding average: at 0.77, about 6 % of faces whose student was removed from
# the gallery (unregistered stand-ins) still matched someone on a single frame, before the name vote, and every student
# who checked in was named within about 1.5 s. The takes were seen before, so these are development numbers.
RECOGNITION_THRESHOLD = 0.77
MATCHING = "centroid"             # a student's score: similarity to the mean of their photo embeddings (see module doc)
GLASSES_RECOGNITION_FLOOR = 0.74  # calibrated on development identities with the checked-in centroid model

_lock = threading.Lock()
_gallery = {}        # student_id_vn -> [embedding, ...]
_without_glasses = {} # alternate gallery when mixed eyewear enrolment is available
_people = {}         # student_id_vn -> {"student_id", "name", "folder_photos" (images in the member's folder),
                     #                   "photos" (embedded and used for recognition), "total" (folder images + card)}
_skipped = []        # [{"student", "file", "reason"}]
_loaded = False
_loading = False
_load_error = None
_load_info = {}      # {"root", "seconds", "cached", "computed"} of the last load
_load_lock = threading.Lock()
_engines = []        # engines whose shared["gallery"] follows the loaded faces (attach)


def is_loading():
    return _loading


def attach(engine):
    """Keep the engine's profiles current and start a load if none ran."""
    _engines.append(engine)
    _publish()
    if not _loaded:
        threading.Thread(target=load_registered, daemon=True, name="gallery-load").start()


def _publish():
    profiles, _ = registered_profiles()
    for engine in _engines:
        engine.shared["gallery"] = profiles[0]
        engine.shared["face_profiles"] = profiles


def _enrolment_root():
    """The folder that holds AppliedML/: the configured Drive root (HAWKEYE_DRIVE_ROOT, or two levels above
    HAWKEYE_VIDEO_ROOT), else the repo folder when AppliedML/ was downloaded into it."""
    for root in (DRIVE_ROOT, REPO_DIR):
        if (root / "AppliedML").is_dir():
            return root
    return DRIVE_ROOT


def _read_photo(path):
    """Any enrolment photo (JPEG, PNG, HEIC from a phone) as a BGR array, upright, at most MAX_SIDE px."""
    import numpy as np
    from PIL import Image, ImageOps

    if path.suffix.lower() in (".heic", ".heif"):
        from pillow_heif import register_heif_opener   # pip install pillow-heif
        register_heif_opener()
    rgb = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.asarray(rgb)[:, :, ::-1].copy()


def _covered(image, landmarks):
    """True when the mask detector says the face is covered; False / None (no answer) otherwise."""
    try:
        return load_infer("mask_detection").check(image, landmarks).get("mask") is True
    except Exception:  # noqa: BLE001 - without the detector, keep the photo
        return False


def _face_crops(image):
    """(recognition crop, box crop) of the photo's largest face, or (None, None) when there is none or it is covered.
    The box crop is for the glasses classifier, which was trained on box crops."""
    import cv2
    from ..pipeline.detector import detect_faces_landmarks

    for conf in (None, RELAXED_FACE_CONF):   # strict first, so normal photos are cropped exactly as before
        for side in SEARCH_SIDES:
            scale = min(1.0, side / max(image.shape[:2]))
            small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
            faces = detect_faces_landmarks(small, min_size=MIN_FACE_PX) if conf is None else \
                detect_faces_landmarks(small, conf=conf, min_size=MIN_FACE_PX)
            if faces:
                f = faces[0]
                if _covered(small, f[5]):
                    return None, None
                return recognition_crop(small, f[:4], f[5]), crop_face(small, f[:4], "face_recognition")
    return None, None


def _signature():
    """Changes when the model or the face finder changes, which invalidates the cached embeddings."""
    def stamp(feature):
        try:
            stat = os.stat(weights_status(feature)["weights"])
            return f"{stat.st_size}-{stat.st_mtime_ns}"
        except OSError:
            return "none"

    model = stamp("face_recognition")
    glasses = stamp("glasses_detection")
    suffix = f"|glasses={glasses}" if glasses != "none" else ""
    return f"{model}|yunet-relaxed|aligned-{ALIGN_VERSION}{suffix}"


def _eyewear(crop):
    """Use a label when the optional model is available; otherwise keep general face matching."""
    try:
        return load_infer("glasses_detection").predict(crop)["glasses"]
    except Exception:  # noqa: BLE001 - an optional classifier must not block enrolment or recognition
        return None


def _read_cache():
    import numpy as np

    try:
        with np.load(EMBEDDING_CACHE, allow_pickle=False) as z:
            keys, vecs, ok = json.loads(str(z["keys"])), z["vectors"], z["found"]
            eyewear = z["eyewear"] if "eyewear" in z.files else np.full(len(keys), -1)
        return {
            k: (vecs[i], None if eyewear[i] < 0 else bool(eyewear[i])) if ok[i] else None
            for i, k in enumerate(keys)
        }
    except Exception:  # noqa: BLE001 - no cache yet, or a damaged one: start again
        return {}


def _write_cache(cache):
    import numpy as np

    try:
        EMBEDDING_CACHE.parent.mkdir(parents=True, exist_ok=True)
        keys = list(cache)
        pairs = [cache[k] for k in keys]
        vecs = np.stack([pair[0] if pair is not None else np.zeros(512, np.float32) for pair in pairs]) if keys \
            else np.zeros((0, 512), np.float32)
        eyewear = np.array([-1 if pair is None or pair[1] is None else int(pair[1]) for pair in pairs], dtype=np.int8)
        tmp = EMBEDDING_CACHE.with_name(EMBEDDING_CACHE.stem + ".tmp.npz")
        np.savez(tmp, keys=json.dumps(keys), vectors=vecs, found=np.array([p is not None for p in pairs]),
                 eyewear=eyewear)
        tmp.replace(EMBEDDING_CACHE)
    except Exception:  # noqa: BLE001 - a read-only disk only costs speed
        pass


def load_registered(force=False):
    """Embed every student's enrolment photos into the registered faces (cached on disk, see the module doc)."""
    global _loaded, _loading, _load_error, _load_info
    if not _load_lock.acquire(blocking=False):
        return                       # another thread is loading; callers see _loading
    try:
        if _loaded and not force:
            return
        _loading, _loaded, _load_error = True, True, None
        started = time.perf_counter()
        root = _enrolment_root()
        sig = _signature()
        infer = load_infer("face_recognition")
        with_eyewear = weights_status("glasses_detection")["found"]
        students = list_students()

        plan = []                    # (student, folder_photos, [files])
        for st in students:
            folder = student_file(st["photo_folder"], root) if st["photo_folder"] else None
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT) if folder and folder.is_dir() else []
            folder_photos = len(files)
            if st["student_card"]:
                files.append(student_file(st["student_card"], root))
            plan.append((st, folder_photos, [f for f in files if f.name.lower() != "desktop.ini"
                                             and not f.name.startswith(SPOOF_PHOTO_PREFIXES)]))

        cache = _read_cache()
        keys = {}                    # file -> cache key (None: unreadable)
        todo = []
        for _, _, files in plan:
            for f in files:
                try:
                    stat = f.stat()
                    keys[f] = f"{f.relative_to(root) if f.is_relative_to(root) else f}|{stat.st_size}|{stat.st_mtime_ns}|{sig}"
                except OSError:
                    keys[f] = None
                if keys[f] is not None and keys[f] not in cache:
                    todo.append(f)

        errors = {}

        def work(f):
            try:
                crop, box_crop = _face_crops(_read_photo(f))
                cache[keys[f]] = (infer.embed(crop), _eyewear(box_crop) if with_eyewear else None) if crop is not None else None
            except Exception as e:  # noqa: BLE001 - one bad photo (e.g. HEIC without pillow-heif) must not stop the rest
                errors[f] = f"{type(e).__name__}: {e}"[:120]

        if todo:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(work, todo))
            live_keys = {k for k in keys.values() if k}
            _write_cache({k: v for k, v in cache.items() if k in live_keys})

        gallery, without_glasses, people, skipped = {}, {}, {}, []
        has_mixed_profiles = False
        for st, folder_photos, files in plan:
            references = []
            for f in files:
                k = keys.get(f)
                if k is None or not f.is_file():
                    skipped.append({"student": st["name"], "file": f.name, "reason": "file not found"})
                elif f in errors:
                    skipped.append({"student": st["name"], "file": f.name, "reason": errors[f]})
                elif cache.get(k) is None:
                    skipped.append({"student": st["name"], "file": f.name, "reason": "no usable face (none found, or covered)"})
                else:
                    references.append(cache[k])
            vectors = [vector for vector, _ in references]
            if vectors:
                sid = st["student_id_vn"]
                gallery[sid] = vectors
                bare = [vector for vector, glasses in references if glasses is False]
                mixed = bool(bare) and any(glasses is True for _, glasses in references)
                without_glasses[sid] = bare if mixed else vectors
                has_mixed_profiles |= mixed
            people[st["student_id_vn"]] = {"student_id": st["student_id_vn"], "name": st["name"],
                                           "folder_photos": folder_photos, "photos": len(vectors), "total": len(files)}
            glasses_count = sum(glasses is True for _, glasses in references)
            bare_count = sum(glasses is False for _, glasses in references)
            if glasses_count or bare_count:
                people[st["student_id_vn"]].update(glasses_photos=glasses_count, no_glasses_photos=bare_count)
        with _lock:
            _gallery.clear(); _gallery.update(gallery)
            _without_glasses.clear()
            if has_mixed_profiles:
                _without_glasses.update(without_glasses)
            _people.clear(); _people.update(people)
            _skipped[:] = skipped
        _publish()
        _load_info = {"root": str(root), "seconds": round(time.perf_counter() - started, 1),
                      "cached": sum(len(f) for _, _, f in plan) - len(todo), "computed": len(todo)}
    except Exception as e:  # noqa: BLE001 - e.g. the face_recognition weights are missing
        _load_error = f"{type(e).__name__}: {e}"
    finally:
        _loading = False
        _load_lock.release()


def registered_faces():
    """A copy of the loaded registered faces for other users (the live cameras):
    ({student_id: [embedding, ...]}, {student_id: name}). Empty until the first load has finished."""
    with _lock:
        return {sid: list(v) for sid, v in _gallery.items()}, {sid: p["name"] for sid, p in _people.items()}


def registered_profiles():
    """Snapshot both gallery views from the same completed enrolment load."""
    with _lock:
        full = {sid: list(vectors) for sid, vectors in _gallery.items()}
        bare = {sid: list(vectors) for sid, vectors in _without_glasses.items()}
        return (full, bare or None), {sid: p["name"] for sid, p in _people.items()}


def _view(infer, profiles, threshold, glasses):
    """(gallery, threshold) for one face: the glasses-free view and the glasses floor apply only to the weights that
    were calibrated for them (checkpoint matching policy "centroid", the draft model)."""
    full, bare = profiles
    if threshold is None:                      # the system-wide value set on the Features demo page, else the default
        from . import thresholds
        threshold = thresholds.get("face_recognition")
        threshold = RECOGNITION_THRESHOLD if threshold is None else threshold
    if bare is not None and infer.matching_strategy() == "centroid":
        if glasses is False:
            full = bare
        elif glasses is True:
            threshold = max(threshold, GLASSES_RECOGNITION_FLOOR)
    return full, threshold


def identify_embedding(infer, embedding, profiles, threshold, glasses=None):
    """Match one (possibly averaged) embedding: (student_id or None, best score, cutoff used)."""
    import numpy as np
    full, threshold = _view(infer, profiles, threshold, glasses)
    if not any(np.size(v) for v in full.values()):
        return None, 0.0, threshold
    e = np.asarray(embedding, dtype=np.float64)
    scores = infer.similarity_scores(e / np.linalg.norm(e), full, gallery_strategy=MATCHING)
    student_id, score = infer.identify_from_scores(scores, threshold)
    return student_id, score, threshold


def identify_face(infer, crop, profiles, threshold, glasses=None, box_crop=None):
    """Match a face crop (a recognition_crop) and return its identity, score and per-face cutoff. glasses: the
    face's eyewear label if known; else it is classified on box_crop (or crop) when the weights use it."""
    if glasses is None and profiles[1] is not None and infer.matching_strategy() == "centroid":
        glasses = _eyewear(box_crop if box_crop is not None else crop)
    return identify_embedding(infer, infer.embed(crop), profiles, threshold, glasses)


def match_scores(infer, crop, profiles, glasses=None):
    """{student_id: similarity} of one face against every registered student, using the same gallery view and
    matching rule as identify_face. For display only: identify_face decides the name."""
    import numpy as np
    full, _ = _view(infer, profiles, None, glasses)
    e = np.asarray(infer.embed(crop), dtype=np.float64)
    return infer.similarity_scores(e / np.linalg.norm(e), full, gallery_strategy=MATCHING)


_reload_wanted = threading.Event()


def roster_changed():
    """Call after the student roster changes (POST /api/students): reloads the registered faces in the background,
    straight away or as soon as a load that is already running ends, so the change is never skipped."""
    _reload_wanted.set()
    threading.Thread(target=_reload_when_free, daemon=True, name="gallery-roster").start()


def _reload_when_free():
    while _reload_wanted.is_set():
        with _load_lock:             # wait for a running load to finish
            pass
        if _reload_wanted.is_set():
            _reload_wanted.clear()
            load_registered(force=True)


def registered(force=False):
    """The registered students for the page: people, photos that were skipped, load info and any error.
    "loading" is true while a load is running (the page polls until it is false)."""
    load_registered(force)
    with _lock:
        return {"people": list(_people.values()), "skipped": list(_skipped), "error": _load_error,
                "loading": _loading, "info": dict(_load_info), "drive_root_exists": _enrolment_root().exists()}
