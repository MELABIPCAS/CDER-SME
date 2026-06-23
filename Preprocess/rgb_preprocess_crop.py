import math
import os
import cv2
import dlib
import numpy as np
import pandas as pd
import torch
import glob
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('preprocess.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def crop_picture(img_rd):

    img_gray = cv2.cvtColor(img_rd, cv2.COLOR_RGB2GRAY)
    faces = detector(img_gray, 0)

    if len(faces) > 0:
        landmarks = np.matrix([[p.x, p.y] for p in predictor(img_rd, faces[0]).parts()])

        landmarks = np.matrix([[p.x, p.y] for p in predictor(img_rd, default_face).parts()])
        print("Warning: No face detected, using default bounding box for landmarks prediction")

    left = landmarks[39]
    right = landmarks[42]

    thete = math.atan(float(right[0, 1] - left[0, 1]) / (right[0, 0] - left[0, 0]))

    gezi = int((right[0, 0] - left[0, 0]) / 2)
    center = [int((right[0, 0] + left[0, 0]) / 2), int((right[0, 1] + left[0, 1]) / 2)]

    a = (center[1] - int(2.3 * gezi))
    b = center[1] + int(5.8 * gezi)

    c = (center[0] - int(3.8 * gezi))
    d = center[0] + int(3.8 * gezi)

    a = max(a, 0)
    c = max(c, 0)
    img_crop = img_rd[a:b, c:d]

    return landmarks, img_crop, a, b, c, d

def tu_landmarks(gray, img_rd, landmark0, frame_shang, frame_left):
    faces = detector(gray, 0)
    if (len(faces) == 0):
        landmark0[:, 0] = landmark0[:, 0] - frame_left
        landmark0[:, 1] = landmark0[:, 1] - frame_shang
        landmarks = landmark0
    else:
        landmarks = np.matrix([[p.x, p.y] for p in predictor(img_rd, faces[0]).parts()])
    return landmarks


def get_roi_bound(low, high, round, landmark0):
    roi1_points = landmark0[low:high]

    roi1_high = roi1_points[:, 0].argmax(axis=0)
    roi1_low = roi1_points[:, 0].argmin(axis=0)
    roi1_left = roi1_points[:, 1].argmin(axis=0)
    roil_right = roi1_points[:, 1].argmax(axis=0)

    roil_h = roi1_points[roi1_high, 0]
    roi1_lo = roi1_points[roi1_low, 0]
    roi1_le = roi1_points[roi1_left, 1]
    roil_r = roi1_points[roil_right, 1]

    roil_h_ex = (roil_h + round)[0, 0]
    roi1_lo_ex = (roi1_lo - round)[0, 0]
    roi1_le_ex = (roi1_le - round)[0, 0]
    roil_r_ex = (roil_r + round)[0, 0]
    return (roil_h_ex), (roi1_lo_ex), (roi1_le_ex), (roil_r_ex)


def get_roi(flow, percent):
    r1, theta1 = cv2.cartToPolar(flow[:, :, 0], flow[:, :, 1], angleInDegrees=True)
    r1 = np.ravel(r1)

    x1 = np.ravel(flow[:, :, 0])
    y1 = np.ravel(flow[:, :, 1])

    arg = np.argsort(r1)
    num = int(len(r1) * (1 - percent))
    x_new = 0
    y_new = 0

    for i in range(num, len(arg)):
        a = arg[i]
        x_new += x1[a]
        y_new += y1[a]
    x = x_new / (len(r1) * percent)
    y = y_new / (len(r1) * percent)
    return x, y

def getdfme(video_path, onset_time, apex_time, save_path=None):

    fps = cap.get(cv2.CAP_PROP_FPS)


    onset_frame = round(onset_time * fps)
    apex_frame = round(apex_time * fps)

    frames = []
    frame_nums = []
    for fn in range(onset_frame, apex_frame + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ret, frame = cap.read()
        frames.append(frame)
        frame_nums.append(fn)

    cap.release()


    getflow(frames, frame_nums, save_path)

def getflow(frames, frame_nums, save_path=None):
    k = 0
    
    for idx, img_rd in enumerate(frames):
        frame_num = frame_nums[idx]
        k += 1
        
        if k == 1:
            landmark0, img_start_crop, frame_shang, frame_xia, frame_left, frame_right = crop_picture(img_rd)
            if save_path:
                save_img_path = os.path.join(save_path, f"img{frame_num:04d}.jpg")
                cv2.imwrite(save_img_path, img_start_crop)
            start_gray = cv2.cvtColor(img_start_crop, cv2.COLOR_BGR2GRAY)
            landmark0 = tu_landmarks(start_gray, img_start_crop, landmark0, frame_shang, frame_left)
            roi2_right, roi2_left, roi2_low, roi2_high = get_roi_bound(29, 31, 13, landmark0)
            prevgray_roi2 = start_gray[roi2_low:roi2_high, roi2_left:roi2_right]
        else:
            img_peak_crop = img_rd[frame_shang:frame_xia, frame_left:frame_right]
            peak_gray = cv2.cvtColor(img_peak_crop, cv2.COLOR_BGR2GRAY)
            peak_gray_roi2 = peak_gray[roi2_low:roi2_high, roi2_left:roi2_right]
            nose_flow = cv2.calcOpticalFlowFarneback(prevgray_roi2, peak_gray_roi2, None, 0.5, 3, 15, 5, 7, 1.5, 0)
            nose_flow = np.array(nose_flow)
            x1, y1 = get_roi(nose_flow[15:-10, 5:-5, :], 0.7)
            
            l = 0
            while (x1 ** 2 + y1 ** 2) > 1:
                l += 1
                if l > 3:
                    break
                frame_left += int(round(x1))
                frame_shang += int(round(y1))
                frame_right += int(round(x1))
                frame_xia += int(round(y1))
                frame_left = max(0, frame_left)
                frame_shang = max(0, frame_shang)
                img_peak_crop = img_rd[frame_shang:frame_xia, frame_left:frame_right]
                peak_gray = cv2.cvtColor(img_peak_crop, cv2.COLOR_BGR2GRAY)
                peak_gray_roi2 = peak_gray[roi2_low:roi2_high, roi2_left:roi2_right]
                nose_flow = cv2.calcOpticalFlowFarneback(prevgray_roi2, peak_gray_roi2, None, 0.5, 3, 15, 5, 7, 1.5, 0)
                nose_flow = np.array(nose_flow)
                x1, y1 = get_roi(nose_flow[15:-10, 5:-5, :], 0.7)
                logger.debug(f"x1 = {x1}, y1 = {y1}, x1^2 + y1^2 = {x1 ** 2 + y1 ** 2}")
            
            if save_path:
                save_img_path = os.path.join(save_path, f"img{frame_num:04d}.jpg")
                cv2.imwrite(save_img_path, img_peak_crop)
            prevgray_roi2 = peak_gray_roi2.copy()

def process_excel_data(excel_path, source_base_dir, target_base_dir):
    try:
        df = pd.read_excel(excel_path, sheet_name="1", header=0)
    except Exception as e:
        return

    df['subject'] = df['subject'].ffill()
    df['type'] = df['type'].ffill()
    df = df.dropna(subset=['onset_time', 'apex_time', 'seq'])

    for index, row in df.iterrows():
        try:
            subject_id = int(row['subject'])
            subject_str = f"{subject_id:03d}"
            type_str = row['type']
            seq_str = f"{int(row['seq']):02d}"

            file_type = type_mapping.get(type_str, type_str.lower())
            possible_extensions = ['.MP4', '.mp4', '.avi', '.mov', '.bag']
            video_path = None
            has_type = False
            for ext in possible_extensions:
                pattern = os.path.join(source_base_dir, f"{subject_str}*{ext}")
                matches = glob.glob(pattern)
                if matches:
                    video_path = matches[0]
                    base_name = os.path.splitext(os.path.basename(video_path))[0]
                    has_type = '_' in base_name and base_name.split('_')[0] in [subject_str, f"sub{subject_str}"]
                    break


            if has_type:
                type_part = base_name[len(subject_str) + 1:] if base_name.startswith(subject_str) else base_name[len(subject_str) + 4:]
                target_dir = os.path.join(target_base_dir, f"{subject_str}_{type_part}", f"seg_{seq_str}")
            else:
                target_dir = os.path.join(target_base_dir, f"{subject_str}", f"seg_{seq_str}")

            onset = float(row['onset_time'])
            apex = float(row['apex_time'])
            getdfme(video_path, onset, apex, target_dir)
        except Exception as e:
            continue