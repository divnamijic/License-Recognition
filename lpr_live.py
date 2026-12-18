"""Live plate recognition from a camera. Keep next to lpr.py.

Usage: lpr_live.py [camera_index or video file]   (default 0, press q to quit)
"""

import sys
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import cv2

from lpr import lpr


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    cap = cv2.VideoCapture(int(arg) if arg.isdigit() else arg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {arg}. Try another index (1, 2, ...).")

    recent = deque(maxlen=5)  # last few readings, to filter out OCR flicker
    label, job, reported = "", None, None

    # OCR is slow, so it runs in the background while the preview stays smooth
    with ThreadPoolExecutor(max_workers=1) as worker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if job is None or job.done():
                if job is not None:
                    text = job.result()
                    valid = text != "NOT FOUND" and "unverified" not in text
                    recent.append(text if valid else None)
                    best, count = Counter(recent).most_common(1)[0]
                    if best and count >= 3:
                        label = best
                        if best != reported:
                            print(best, flush=True)
                            reported = best
                    elif not any(recent):
                        label, reported = "", None
                scale = 1600 / frame.shape[1]
                job = worker.submit(lpr, cv2.resize(frame, None, fx=scale, fy=scale))
            # Display plate characters on the camera
            cv2.putText(
                frame,
                label.translate(str.maketrans("ČŠŽ", "CSZ")),
                (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                4,
            )
            cv2.imshow("Plate recognition (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
