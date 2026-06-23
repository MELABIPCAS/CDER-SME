import os
import pandas as pd
import numpy as np
import cv2
import openpyxl


FRAME_INTERVAL = 16667
WIDTH, HEIGHT = 640, 480
Tau = 66668.0

def build_on_off_time(events, H, W, tau=Tau):

    if events.size == 0:
        return np.zeros((H, W, 3), dtype=np.uint8)

    ts, xs, ys, ps = events[:, 0], events[:, 1], events[:, 2], events[:, 3]
    on_img = np.zeros((H, W), dtype=np.float32)
    off_img = np.zeros((H, W), dtype=np.float32)
    time_surface = np.zeros((H, W), dtype=np.float32)

    t_current = ts.max()

    recent_times = np.full((H, W), -np.inf)

    for xi, yi, ti, pi in zip(xs, ys, ts, ps):
        xi, yi = int(xi), int(yi)
        if 0 <= xi < W and 0 <= yi < H:
            if pi == 1:
                on_img[yi, xi] += 1
                recent_times[yi, xi] = max(recent_times[yi, xi], ti)
            else:
                off_img[yi, xi] += 1
                recent_times[yi, xi] = max(recent_times[yi, xi], ti)

    time_surface = np.exp(-(t_current - recent_times) / tau)
    time_surface = np.where(recent_times == -np.inf, 0, time_surface)

    if np.max(on_img) > 0:
        on_img /= np.max(on_img)
    if np.max(off_img) > 0:
        off_img /= np.max(off_img)
    time_surface = np.clip(time_surface, 0, 1)

    img = np.stack([on_img, off_img, time_surface], axis=-1)
    img = (img * 255).astype(np.uint8)
    return img



def generate_frames_for_clip(csv_file, start_us, peak_us, out_dir, clip_id):
    df = pd.read_csv(csv_file)
    ts, xs, ys, ps = df["timestamp"].values, df["x"].values, df["y"].values, df["polarity"].values

    peak_start = peak_us
    peak_end = peak_us + FRAME_INTERVAL
    mask = (ts >= peak_start) & (ts < peak_end)

    events = np.stack([ts[mask], xs[mask], ys[mask], ps[mask]], axis=-1)
    frame_peak = build_on_off_time(events, HEIGHT, WIDTH)
    cv2.imwrite(os.path.join(out_dir, f"clip_{clip_id}_peak.png"), frame_peak)

    pre2_start = peak_us - 2 * FRAME_INTERVAL
    mask = (ts >= pre2_start) & (ts < peak_end)
    events = np.stack([ts[mask], xs[mask], ys[mask], ps[mask]], axis=-1)
    frame_peak2 = build_on_off_time(events, HEIGHT, WIDTH)
    cv2.imwrite(os.path.join(out_dir, f"clip_{clip_id}_peak2.png"), frame_peak2)

    mask = (ts >= start_us) & (ts < peak_end)
    events = np.stack([ts[mask], xs[mask], ys[mask], ps[mask]], axis=-1)
    frame_peak3 = build_on_off_time(events, HEIGHT, WIDTH)
    cv2.imwrite(os.path.join(out_dir, f"clip_{clip_id}_peak3.png"), frame_peak3)


def process_subject(subject_dir, annotation_xlsx, out_root):
    wb = openpyxl.load_workbook(annotation_xlsx)
    sheet = wb.active

    for row in sheet.iter_rows(min_row=2, values_only=True):
        clip_id, start_us, peak_us, end_us = row
        csv_file = os.path.join(subject_dir, f"event_clip_{clip_id}.csv")
        if not os.path.exists(csv_file):
            print(f"Missing {csv_file}")
            continue

        out_dir = os.path.join(out_root, os.path.basename(subject_dir))
        os.makedirs(out_dir, exist_ok=True)

        generate_frames_for_clip(csv_file, start_us, peak_us, out_dir, clip_id)


def process_all(event_clip_root, annotation_root, out_root):

    subjects = sorted([d for d in os.listdir(event_clip_root) if d.startswith("event_clips_subject_")])

    for subject in subjects:
        subject_id = subject.split("_")[-1]  # 027
        subject_dir = os.path.join(event_clip_root, subject)
        annotation_xlsx = os.path.join(annotation_root, f"event_cam_annotations_{subject_id}.xlsx")

        if not os.path.exists(annotation_xlsx):
            print(f"Missing annotation for subject {subject_id}")
            continue

        print(f"Processing subject {subject_id} ...")
        process_subject(subject_dir, annotation_xlsx, out_root)
