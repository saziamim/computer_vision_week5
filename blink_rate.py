"""
Blink-rate measurement (movie vs reading) using your webcam + MediaPipe FaceMesh.

What it does
- Opens webcam, tracks eyes, counts blinks using an EAR-like ratio.
- Saves a CSV summary for each sample (1-minute movie clip or 1-page reading sample).
- You can run multiple trials and then aggregate them.

Install (recommended in a conda env)
    pip install opencv-python mediapipe numpy pandas

Run examples
1) Movie sample (exactly 60 seconds)
    python blink_rate.py --mode movie --duration 60 --out outputs/movie_clip1.csv

2) Document/page sample (you decide when to stop)
    python blink_rate.py --mode doc --out outputs/doc_page1.csv
    - Press 'q' to stop when you finish the page.

3) Aggregate all saved CSVs
    python blink_rate.py --aggregate outputs/*.csv

Notes
- Try good lighting, face centered, avoid large head motion.
- If blink detection is too sensitive, adjust --ear-threshold or --min-closed-frames.
"""

import argparse
import csv
import glob
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

try:
    import mediapipe as mp
except ImportError as e:
    raise SystemExit(
        "mediapipe not installed. Run: pip install mediapipe"
    ) from e


# MediaPipe FaceMesh landmark indices for eyes:
# These are commonly used points around the eye contour in FaceMesh.
LEFT_EYE = [33, 160, 158, 133, 153, 144]   # outer, upper1, upper2, inner, lower2, lower1
RIGHT_EYE = [362, 385, 387, 263, 373, 380] # outer, upper1, upper2, inner, lower2, lower1


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(landmarks_xy: np.ndarray, eye_idx: list[int]) -> float:
    """
    EAR-like measure:
      EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)
    Using 6 points: [p1, p2, p3, p4, p5, p6]
    """
    p1 = landmarks_xy[eye_idx[0]]
    p2 = landmarks_xy[eye_idx[1]]
    p3 = landmarks_xy[eye_idx[2]]
    p4 = landmarks_xy[eye_idx[3]]
    p5 = landmarks_xy[eye_idx[4]]
    p6 = landmarks_xy[eye_idx[5]]

    vert1 = _dist(p2, p6)
    vert2 = _dist(p3, p5)
    horiz = _dist(p1, p4)

    if horiz <= 1e-6:
        return 0.0
    return (vert1 + vert2) / (2.0 * horiz)


@dataclass
class BlinkCounterConfig:
    ear_threshold: float = 0.22          # typical range ~0.18–0.25 depending on face/cam
    min_closed_frames: int = 2           # how many consecutive frames below threshold to count a blink
    debounce_frames: int = 4             # prevent double-counting blinks too close together
    draw_overlay: bool = True


class BlinkCounter:
    def __init__(self, cfg: BlinkCounterConfig):
        self.cfg = cfg
        self.blinks = 0

        self._closed_frames = 0
        self._debounce = 0
        self._was_closed = False

    def update(self, ear: float) -> tuple[int, bool]:
        """
        Returns: (total_blinks, is_closed)
        """
        is_closed = ear < self.cfg.ear_threshold

        if self._debounce > 0:
            self._debounce -= 1

        if is_closed:
            self._closed_frames += 1
            self._was_closed = True
        else:
            # Transition from closed -> open; if it was closed long enough, count a blink
            if self._was_closed and self._closed_frames >= self.cfg.min_closed_frames and self._debounce == 0:
                self.blinks += 1
                self._debounce = self.cfg.debounce_frames

            self._closed_frames = 0
            self._was_closed = False

        return self.blinks, is_closed


def ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def run_session(mode: str, out_csv: str, duration_s: float | None, cam_index: int, cfg: BlinkCounterConfig) -> None:
    ensure_dir(out_csv)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam index {cam_index}. Try --cam 0 or --cam 1.")

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,  # helps around eyes
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    counter = BlinkCounter(cfg)

    start = time.time()
    last = start
    frame_count = 0

    # For per-frame logging (optional but useful)
    per_frame_rows = []

    print("\nControls:")
    print(" - Press 'q' to stop (doc mode, or to stop early).")
    if mode == "movie":
        print(f" - Movie mode will auto-stop after {duration_s:.0f} seconds.\n")
    else:
        print(" - Doc mode runs until you press 'q'.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed; stopping.")
            break

        now = time.time()
        elapsed = now - start

        # Stop conditions
        if mode == "movie" and duration_s is not None and elapsed >= duration_s:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(frame_rgb)

        ear = np.nan
        is_closed = False

        if results.multi_face_landmarks:
            h, w = frame.shape[:2]
            face = results.multi_face_landmarks[0]

            # Convert landmarks to pixel coords array [468/478, 2]
            pts = np.array([(lm.x * w, lm.y * h) for lm in face.landmark], dtype=np.float32)

            left_ear = eye_aspect_ratio(pts, LEFT_EYE)
            right_ear = eye_aspect_ratio(pts, RIGHT_EYE)
            ear = float((left_ear + right_ear) / 2.0)

            blinks, is_closed = counter.update(ear)

            if cfg.draw_overlay:
                # Draw minimal overlay: text + eye points
                cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, f"Blinks: {counter.blinks}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, f"Time: {elapsed:.1f}s", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                for idx in LEFT_EYE + RIGHT_EYE:
                    x, y = int(pts[idx][0]), int(pts[idx][1])
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
        else:
            if cfg.draw_overlay:
                cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.putText(frame, f"Time: {elapsed:.1f}s", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # FPS estimate
        dt = now - last
        last = now
        if dt > 0:
            fps = 1.0 / dt
        else:
            fps = np.nan

        per_frame_rows.append(
            {
                "t_sec": elapsed,
                "ear": ear,
                "is_closed": int(is_closed),
                "blinks_total": counter.blinks,
                "fps_inst": fps,
            }
        )

        frame_count += 1

        cv2.imshow("Blink Rate Recorder", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    end = time.time()
    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

    total_time = end - start
    total_blinks = counter.blinks
    rate_bps = total_blinks / total_time if total_time > 0 else np.nan

    # Write a compact summary CSV (one row) + include config + mode
    summary_fields = [
        "mode",
        "timestamp_iso",
        "total_time_sec",
        "total_blinks",
        "blink_rate_blinks_per_sec",
        "ear_threshold",
        "min_closed_frames",
        "debounce_frames",
        "camera_index",
        "frames_captured",
    ]

    timestamp_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        w.writerow(
            {
                "mode": mode,
                "timestamp_iso": timestamp_iso,
                "total_time_sec": round(total_time, 3),
                "total_blinks": int(total_blinks),
                "blink_rate_blinks_per_sec": round(rate_bps, 6) if np.isfinite(rate_bps) else "",
                "ear_threshold": cfg.ear_threshold,
                "min_closed_frames": cfg.min_closed_frames,
                "debounce_frames": cfg.debounce_frames,
                "camera_index": cam_index,
                "frames_captured": frame_count,
            }
        )

    # Also save per-frame log beside it (handy for debugging/plots)
    per_frame_path = os.path.splitext(out_csv)[0] + "_frames.csv"
    pd.DataFrame(per_frame_rows).to_csv(per_frame_path, index=False)

    print("\nSaved:")
    print(f" - Summary: {out_csv}")
    print(f" - Per-frame: {per_frame_path}")
    print(f"\nResult: {total_blinks} blinks in {total_time:.2f}s => {rate_bps:.4f} blinks/sec\n")


def aggregate(glob_pattern: str) -> None:
    paths = sorted(glob.glob(glob_pattern))
    if not paths:
        raise SystemExit(f"No files matched: {glob_pattern}")

    dfs = []
    for p in paths:
        try:
            df = pd.read_csv(p)
            # summary CSV is 1 row; ignore per-frame logs by requiring "blink_rate_blinks_per_sec" column
            if "blink_rate_blinks_per_sec" in df.columns:
                df["source_file"] = os.path.basename(p)
                dfs.append(df)
        except Exception:
            continue

    if not dfs:
        raise SystemExit("No summary CSVs found in the matched files (did you pass outputs/*.csv?).")

    all_df = pd.concat(dfs, ignore_index=True)
    all_df["blink_rate_blinks_per_sec"] = pd.to_numeric(all_df["blink_rate_blinks_per_sec"], errors="coerce")
    all_df = all_df.dropna(subset=["blink_rate_blinks_per_sec"])

    print("\nPer-trial summary:")
    print(all_df[["source_file", "mode", "total_time_sec", "total_blinks", "blink_rate_blinks_per_sec"]].to_string(index=False))

    grouped = all_df.groupby("mode")["blink_rate_blinks_per_sec"]
    agg = grouped.agg(["count", "mean", "std", "min", "max"]).reset_index()

    print("\nAggregate by mode (blinks/sec):")
    print(agg.to_string(index=False))

    # Optional: also show blinks/min for readability
    agg2 = agg.copy()
    for col in ["mean", "std", "min", "max"]:
        agg2[col] = agg2[col] * 60.0
    print("\nAggregate by mode (blinks/min):")
    print(agg2.to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["movie", "doc"], help="movie=auto-stop after duration; doc=stop with q")
    p.add_argument("--duration", type=float, default=60.0, help="Seconds (used in movie mode). Default 60.")
    p.add_argument("--out", type=str, default="outputs/sample.csv", help="Output summary CSV path.")
    p.add_argument("--cam", type=int, default=0, help="Webcam index (0 is default).")

    p.add_argument("--ear-threshold", type=float, default=0.22, help="Lower => fewer blinks detected; higher => more.")
    p.add_argument("--min-closed-frames", type=int, default=2, help="Consecutive frames eyes must be 'closed' to count.")
    p.add_argument("--debounce-frames", type=int, default=4, help="Frames to wait after counting a blink.")
    p.add_argument("--no-overlay", action="store_true", help="Disable overlay drawing.")
    p.add_argument("--aggregate", type=str, default=None, help="Aggregate summary CSVs, e.g. outputs/*.csv")

    args = p.parse_args()

    if args.aggregate:
        aggregate(args.aggregate)
        return

    cfg = BlinkCounterConfig(
        ear_threshold=args.ear_threshold,
        min_closed_frames=args.min_closed_frames,
        debounce_frames=args.debounce_frames,
        draw_overlay=not args.no_overlay,
    )

    if args.mode == "movie":
        run_session("movie", args.out, args.duration, args.cam, cfg)
    elif args.mode == "doc":
        run_session("doc", args.out, None, args.cam, cfg)
    else:
        raise SystemExit("Provide --mode movie or --mode doc, or use --aggregate.")


if __name__ == "__main__":
    main()