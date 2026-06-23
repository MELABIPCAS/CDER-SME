import os
import cv2
import numpy as np
import torch
import re
from network.E_TMA import E_TMA

e_tma = E_TMA().to(DEVICE)

def load_and_preprocess_image(image_path, target_size=(640,480), save_debug=False, debug_dir="./debug_resized"):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError("Error")
    h0, w0 = img.shape[:2]
    target_w, target_h = target_size

    scale = min(target_w / w0, target_h / h0)
    new_w, new_h = int(w0 * scale), int(h0 * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((target_h, target_w, 3), dtype=resized.dtype)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    if save_debug:
        os.makedirs(debug_dir, exist_ok=True)
        save_name = os.path.basename(image_path).replace('.', '_resized.')
        debug_path = os.path.join(debug_dir, save_name)
        cv2.imwrite(debug_path, canvas)

    img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2,0,1))
    img = torch.from_numpy(img).unsqueeze(0).to(DEVICE)
    return img

def extract_group_key(fname):
    m = re.match(r"(?i)(.+?)_peak(?:\d*)\.(png|jpg|jpeg)$", fname)
    if m:
        return m.group(1)
    return None

def peak_sort_key(fname):
    m = re.search(r"(?i)_peak(\d*)\.(png|jpg|jpeg)$", fname)
    if not m:
        return 0
    num = m.group(1)
    return 1 if num == "" else int(num)

def process_group(group_key, files, subject_name):
    files_sorted = sorted(files, key=peak_sort_key)
    if len(files_sorted) < 3:
        return False

    chosen = files_sorted[:3]
    imgs = []
    for f in chosen:
        p = os.path.join(ROOT_DIR, subject_name, f)
        try:
            imgs.append(load_and_preprocess_image(p))
        except FileNotFoundError as e:
            return False

    with torch.no_grad():
        fused = e_tma(imgs[0], imgs[1], imgs[2])

    safe_group = group_key.replace("/", "_")
    out_fname = f"{subject_name}_{safe_group}_fused.npy"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, out_fname)
    np.save(out_path, fused.cpu().numpy())

    return True

def main():
    total_groups_found = 0
    total_processed = 0
    total_skipped = 0

    for subject_name in sorted(os.listdir(ROOT_DIR)):
        subject_path = os.path.join(ROOT_DIR, subject_name)
        if not os.path.isdir(subject_path):
            continue

        all_files = sorted([f for f in os.listdir(subject_path) if f.lower().endswith((".png",".jpg",".jpeg"))])

        groups = {}
        for f in all_files:
            key = extract_group_key(f)
            if key is None:
                continue
            groups.setdefault(key, []).append(f)

        total_groups_found += len(groups)

        for group_key, files in sorted(groups.items()):
            ok = process_group(group_key, files, subject_name)
            if ok:
                total_processed += 1
            else:
                total_skipped += 1