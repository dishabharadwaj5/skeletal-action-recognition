"""Extract MediaPipe Pose keypoints from every video in a folder tree, in the
same JSON format as the NTU exports, keeping the class-folder structure.

Run in Google Colab (videos stay in your Drive):

    # cell 1
    !pip install -q mediapipe opencv-python-headless
    from google.colab import drive; drive.mount('/content/drive')

    # cell 2  (upload this file to Colab first, or put it in Drive)
    !python extract_mediapipe.py \
        --input  "/content/drive/MyDrive/<path to>/combo vids" \
        --output "/content/drive/MyDrive/combo_json" \
        --zip    "/content/drive/MyDrive/combo_json.zip"

MediaPipe backends: old versions have the "solutions" API (what most Colab
notebooks used, model_complexity 0/1/2); new versions only have the Tasks
PoseLandmarker, whose lite/full/heavy models correspond to complexity 0/1/2.
The script uses "solutions" if present, otherwise downloads the Tasks model.
Which one was used is written into every JSON ("backend") and printed.
For the closest match to your NTU exports, use the same backend they were made with.

It is safe to re-run after a disconnect: videos whose JSON already exists are skipped.

Before extracting, every video's bytes are hashed. Videos that are exact copies
of another video are NOT extracted (that would only create duplicate training
data); they are listed in duplicates.json and in the printed summary.

Output per video (identical layout to the NTU files):
{
  "video": "<path>", "num_frames": T, "num_keypoints": 33,
  "coordinates": ["x", "y", "z"],
  "frames": [{"frame": t, "detected": true/false,
              "keypoints": [[x, y, z] * 33],              # x, y in [0,1]
              "normalized_keypoints": [[x, y, z] * 33]}]  # minus hip midpoint
}
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import defaultdict

VIDEO_EXT = (".avi", ".mp4", ".mov", ".mkv", ".webm")


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


TASK_MODELS = {0: "lite", 1: "full", 2: "heavy"}
TASK_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_{m}/float16/latest/pose_landmarker_{m}.task")


class PoseBackend:
    """Same interface for the old 'solutions' API and the new Tasks API."""

    def __init__(self, complexity=1, model_dir="."):
        import mediapipe as mp
        self.mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            self.name = f"solutions.pose (model_complexity={complexity})"
            self.kind = "solutions"
            self._complexity = complexity
        else:
            import urllib.request
            m = TASK_MODELS[complexity]
            path = os.path.join(model_dir, f"pose_landmarker_{m}.task")
            if not os.path.exists(path):
                print(f"downloading MediaPipe pose model '{m}' ...")
                urllib.request.urlretrieve(TASK_URL.format(m=m), path)
            self.name = f"tasks.PoseLandmarker ({m})"
            self.kind = "tasks"
            self._model_path = path
        self.mp_version = getattr(mp, "__version__", "?")

    def new_video(self):
        """Fresh tracker per video, so tracking never carries across videos."""
        if self.kind == "solutions":
            self._pose = self.mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity=self._complexity,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self._model_path),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
            self._pose = vision.PoseLandmarker.create_from_options(opts)

    def detect(self, rgb, timestamp_ms):
        """-> list of 33 [x, y, z] or None"""
        if self.kind == "solutions":
            res = self._pose.process(rgb)
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self._pose.detect_for_video(img, int(timestamp_ms))
            lms = res.pose_landmarks[0] if res.pose_landmarks else None
        return None if lms is None else [[lm.x, lm.y, lm.z] for lm in lms]

    def end_video(self):
        self._pose.close()


def extract(video_path, backend):
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step_ms = 1000.0 / fps if fps > 0 else 33.333
    backend.new_video()
    frames, t = [], 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            kp = backend.detect(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), t * step_ms)
            if kp is not None:
                hx = (kp[23][0] + kp[24][0]) / 2; hy = (kp[23][1] + kp[24][1]) / 2
                hz = (kp[23][2] + kp[24][2]) / 2
                norm = [[x - hx, y - hy, z - hz] for x, y, z in kp]
                frames.append({"frame": t, "detected": True, "keypoints": kp,
                               "normalized_keypoints": norm})
            else:
                frames.append({"frame": t, "detected": False, "keypoints": [],
                               "normalized_keypoints": []})
            t += 1
    finally:
        cap.release()
        backend.end_video()
    return {"video": video_path, "num_frames": len(frames), "num_keypoints": 33,
            "coordinates": ["x", "y", "z"], "fps": fps, "width": w, "height": h,
            "backend": backend.name, "mediapipe_version": backend.mp_version,
            "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder containing one folder per class")
    ap.add_argument("--output", required=True)
    ap.add_argument("--zip", default=None, help="also write a zip of the output here")
    ap.add_argument("--model-complexity", type=int, default=1, help="0, 1 or 2")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="extract byte-identical copies too")
    a = ap.parse_args()

    videos = []
    for root, _, files in os.walk(a.input):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXT):
                videos.append(os.path.join(root, f))
    videos.sort()
    if not videos:
        sys.exit(f"no videos found under {a.input}")
    print(f"found {len(videos)} videos; hashing to find exact duplicates ...")

    first_with_hash, dupes = {}, []
    per_class = defaultdict(lambda: {"videos": 0, "unique": 0})
    todo = []
    for v in videos:
        rel = os.path.relpath(v, a.input)
        cls = rel.split(os.sep)[0] if os.sep in rel else "(no class folder)"
        per_class[cls]["videos"] += 1
        h = md5_file(v)
        if h in first_with_hash:
            dupes.append({"video": rel, "same_as": first_with_hash[h]})
            if not a.keep_duplicates:
                continue
        else:
            first_with_hash[h] = rel
            per_class[cls]["unique"] += 1
        todo.append(v)

    os.makedirs(a.output, exist_ok=True)
    with open(os.path.join(a.output, "duplicates.json"), "w") as f:
        json.dump({"per_class": per_class, "duplicates": dupes}, f, indent=1)
    print(f"\n{'class':<40}{'videos':>7}{'unique':>8}")
    for cls in sorted(per_class):
        c = per_class[cls]
        flag = "   <-- all copies of one video" if c["unique"] == 1 and c["videos"] > 1 else ""
        print(f"{cls:<40}{c['videos']:>7}{c['unique']:>8}{flag}")
    print(f"\n{len(dupes)} exact duplicates skipped; extracting {len(todo)} videos\n")

    backend = PoseBackend(a.model_complexity, model_dir=os.getcwd())
    print(f"MediaPipe {backend.mp_version}, backend: {backend.name}\n")
    log = []
    t0 = time.time()
    for i, v in enumerate(todo, 1):
        rel = os.path.relpath(v, a.input)
        out = os.path.join(a.output, os.path.splitext(rel)[0] + ".json")
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            d = extract(v, backend)
            det = sum(fr["detected"] for fr in d["frames"])
            with open(out + ".tmp", "w") as f:
                json.dump(d, f)
            os.replace(out + ".tmp", out)          # never leave half-written files
            log.append({"video": rel, "frames": d["num_frames"], "detected": det})
            print(f"[{i}/{len(todo)}] {rel}: {d['num_frames']} frames, {det} detected "
                  f"({time.time() - t0:.0f}s)")
        except Exception as e:
            log.append({"video": rel, "error": str(e)})
            print(f"[{i}/{len(todo)}] {rel}: FAILED ({e})")
    with open(os.path.join(a.output, "extraction_log.json"), "w") as f:
        json.dump(log, f, indent=1)

    bad = [x for x in log if "error" in x or x.get("detected", 1) == 0]
    print(f"\ndone. {len(bad)} videos failed or had no person detected"
          + (": " + ", ".join(x["video"] for x in bad[:10]) if bad else ""))
    if a.zip:
        base = a.zip[:-4] if a.zip.endswith(".zip") else a.zip
        shutil.make_archive(base, "zip", a.output)
        print(f"zipped to {base}.zip — upload this file")


if __name__ == "__main__":
    main()
