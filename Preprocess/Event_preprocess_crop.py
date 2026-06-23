import os
import re
import cv2


WIDTH, HEIGHT = 640, 480

PAD = 0

os.makedirs(OUT_ROOT, exist_ok=True)


def load_face_positions(txt_path):
    mapping = {}
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"face positions file not found: {txt_path}")

    num_skipped = 0
    with open(txt_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            if "\t" in s:
                key, val = s.split("\t", 1)
            else:
                parts = s.split()
                if len(parts) < 2:
                    num_skipped += 1
                    continue
                key, val = parts[0], parts[1]

            val = val.strip()
            if val.upper() == "NONE":
                mapping[key] = None
                continue

            nums = re.findall(r"-?\d+", val)
            if len(nums) >= 4:
                x1, y1, x2, y2 = map(int, nums[:4])
                mapping[key] = (x1, y1, x2, y2)
    return mapping


def extract_clip_id(filename):
    m = re.search(r"clip_(\d+)_", filename)
    if m:
        return m.group(1)
    m2 = re.search(r"clip_(\d+)\.", filename)
    if m2:
        return m2.group(1)
    return None


def process_all(face_txt, frames_root, out_root):
    face_map = load_face_positions(face_txt)
    print(f"[INFO] loaded {len(face_map)} face entries from {face_txt}")

    total_saved = 0
    total_skipped_none = 0
    total_skipped_nomatch = 0
    total_errors = 0

    for subject_dir_name in sorted(os.listdir(frames_root)):
        subject_dir = os.path.join(frames_root, subject_dir_name)
        if not os.path.isdir(subject_dir):
            continue

        if subject_dir_name.startswith("event_clips_subject_"):
            subj_id = "subject_" + subject_dir_name.split("_")[-1]
        elif subject_dir_name.startswith("subject_"):
            subj_id = subject_dir_name
        else:
            m = re.search(r"(\d{2,})", subject_dir_name)
            if m:
                subj_id = f"subject_{m.group(1)}"
            else:
                subj_id = subject_dir_name

        out_subdir = os.path.join(out_root, subject_dir_name)
        os.makedirs(out_subdir, exist_ok=True)

        for fname in sorted(os.listdir(subject_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            clip_id = extract_clip_id(fname)
            if clip_id is None:
                total_errors += 1
                continue

            key = f"{subj_id}_event_clip_{clip_id}"

            in_path = os.path.join(subject_dir, fname)
            out_path = os.path.join(out_subdir, fname)

            if key not in face_map:
                total_skipped_nomatch += 1
                continue

            bbox = face_map[key]
            if bbox is None:
                total_skipped_none += 1
                continue

            x1, y1, x2, y2 = bbox
            x1p = max(0, x1 - PAD)
            y1p = max(0, y1 - PAD)
            x2p = min(WIDTH, x2 + PAD)
            y2p = min(HEIGHT, y2 + PAD)

            img = cv2.imread(in_path)
            if img is None:
                total_errors += 1
                continue

            if x1p >= x2p or y1p >= y2p:
                total_errors += 1
                continue

            crop = img[y1p:y2p, x1p:x2p]
            if crop.size == 0:            total_errors += 1
                continue

            cv2.imwrite(out_path, crop)
            total_saved += 1

