import numpy as np
import cv2
import struct
import argparse
import os
import pandas as pd
import torch
import dlib
import re
import glob
from options.inference_options import set_inference_options


MAGIC_NUMBER = 0x5A7FDDAA 
class EvsRaw:
    MAX_COLS = 640
    MAX_ROWS = 480
    EVS_FRAME_HEAD_OFFSET = 30
    EVS_FRAME_HEAD_MASK = (0b11)
    EVS_FRAME_COLUMN_OFFSET = 2
    EVS_FRAME_COLUMN_MASK = (0x3FF)
    EVS_FRAME_ROW_GROUP_OFFSET = 24
    EVS_FRAME_ROW_GROUP_MASK = (0x3F)
    EVS_FRAME_ONOFF_OFFSET = 0
    EVS_FRAME_ONOFF_MASK = (0xFFFFFF)
    EVENT_FIND_NONE = 0
    EVENT_FIND_COLUMN = 1
    EVENT_FIND_TIMESTAMP = 2
    EVS_FRAME_HEAD_MANAGE = 0b00
    EVS_FRAME_HEAD_COLUMN = 0b01
    EVS_FRAME_HEAD_TIMESTAMP = 0b10
    EVS_FRAME_HEAD_EVENT_ONOFF = 0b11
    INVALID_US = -1
    def __init__(self, output_file_path):
        self.u32_raw_data_init()
        self.output_file = open(output_file_path, 'w')  
        self.output_file.write("640,480\n")  
        self.crop_x = 0
        self.crop_y = 0
        self.crop_width = 0
        self.crop_height = 0
        self.red_threshold = 160
        self.first_change_detected = False
        self.change_timestamp = None
        self.first_t_us = None  
    def u32_raw_data_init(self):
        self.column_idx = 0
        self.evs_col_time_st = self.EVENT_FIND_NONE
        self.timestamp = 0
        self.cur_t_us = 0
        self.superps_interval_us = 10000
        self.this_period_first_t_us = self.INVALID_US
        self.superps_img = np.zeros((self.MAX_ROWS, self.MAX_COLS, 3), dtype=np.uint8)
        self.red_count = 0  
    def set_crop_area(self, x, y, width, height):
        self.crop_x = x
        self.crop_y = y
        self.crop_width = width
        self.crop_height = height
    def handle_u32_raw(self, one_pkt):
        u32_arr = struct.unpack('I' * (len(one_pkt) // 4), one_pkt)
        for value in u32_arr:
            u32_header_type = (value >> self.EVS_FRAME_HEAD_OFFSET) & self.EVS_FRAME_HEAD_MASK
            if self.EVS_FRAME_HEAD_COLUMN == u32_header_type:
                self.column_idx = (value >> self.EVS_FRAME_COLUMN_OFFSET) & self.EVS_FRAME_COLUMN_MASK
                if self.column_idx >= self.MAX_COLS:
                    self.evs_col_time_st = self.EVENT_FIND_NONE
                    continue
                self.evs_col_time_st = self.EVENT_FIND_COLUMN
                self.timestamp = (value & 0x03) << 30
            elif (self.EVENT_FIND_COLUMN == self.evs_col_time_st) and \
                (self.EVS_FRAME_HEAD_TIMESTAMP == ((value >> self.EVS_FRAME_HEAD_OFFSET) & self.EVS_FRAME_HEAD_MASK)):
                self.evs_col_time_st = self.EVENT_FIND_TIMESTAMP
                self.timestamp |= value & 0x3FFFFFFF
                self.cur_t_us = ((self.timestamp >> 10) & 0x3FFFFF) * 1000 + (self.timestamp & 0x3FF)
                if self.first_t_us is None:
                    self.first_t_us = self.cur_t_us
                if self.INVALID_US == self.this_period_first_t_us:
                    if self.cur_t_us < self.superps_interval_us:
                        self.this_period_first_t_us = 0
                    else:
                        self.this_period_first_t_us = self.cur_t_us - (self.cur_t_us % self.superps_interval_us)
                elif (self.cur_t_us < self.this_period_first_t_us) or \
                       self.cur_t_us >= (self.this_period_first_t_us + self.superps_interval_us):
                    self.handle_one_period_superps()
                    if self.cur_t_us < self.this_period_first_t_us or \
                        self.cur_t_us >= (self.this_period_first_t_us + 10 * self.superps_interval_us):
                        self.this_period_first_t_us = self.INVALID_US
                    else:
                        self.this_period_first_t_us += self.superps_interval_us
            elif (self.EVENT_FIND_TIMESTAMP == self.evs_col_time_st) and \
                (self.EVS_FRAME_HEAD_EVENT_ONOFF == ((value >> self.EVS_FRAME_HEAD_OFFSET) & self.EVS_FRAME_HEAD_MASK)):
                base_row_idx = ((value >> self.EVS_FRAME_ROW_GROUP_OFFSET) & self.EVS_FRAME_ROW_GROUP_MASK) * 12
                if (base_row_idx + 11) >= self.MAX_ROWS:
                    continue
                base_reversal_row_idx = self.MAX_ROWS - 1 - base_row_idx
                for jj in range(12):
                    on_flag = (value >> (jj + 12)) & 0b1
                    off_flag = (value >> jj) & 0b1
                    row_idx = base_reversal_row_idx - jj
                    if on_flag:
                        self.superps_img[row_idx, self.column_idx, 2] = 255
                        self.save_event(self.cur_t_us, self.column_idx, row_idx, 1) 
                        if self.is_in_crop_area(row_idx, self.column_idx):  
                            self.red_count += 1
                    elif off_flag:
                        self.superps_img[row_idx, self.column_idx, 1] = 255
                        self.save_event(self.cur_t_us, self.column_idx, row_idx, 0) 
            else:
                self.evs_col_time_st = self.EVENT_FIND_NONE
    def handle_one_period_superps(self):
        if self.red_count > self.red_threshold and not self.first_change_detected:
            self.first_change_detected = True
            self.change_timestamp = (self.cur_t_us - self.first_t_us) / 1000000.0
        self.red_count = 0
        self.superps_img.fill(0)
    def save_event(self, timestamp, x, y, polarity):
        self.output_file.write(f"{timestamp},{x},{y},{polarity}\n") 
    def close_output_file(self):
        self.output_file.close()  
    def is_in_crop_area(self, row_idx, col_idx):
        return self.crop_x <= col_idx < self.crop_x + self.crop_width and self.crop_y <= row_idx < self.crop_y + self.crop_height

def detect_seven_segment_orb(input_image, template):
    orb = cv2.ORB_create()
    kp1, des1 = orb.detectAndCompute(template, None)
    kp2, des2 = orb.detectAndCompute(input_image, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    h, w = template.shape
    pts = np.float32([[0, 0], [0, h], [w, h], [w, 0]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, M)
    top_left = (int(dst[0][0][0]), int(dst[0][0][1]))
    bottom_right = (int(dst[2][0][0]), int(dst[2][0][1]))
    return top_left, bottom_right

def extract_subject_id(video_filename):
    match = re.search(r"(\d{3})", video_filename)
    return int(match.group(1)) if match else None

def process_one_subject(bag_file, video_file, excel_path, template_path, output_csv):
    output_file_path = output_csv
    obj_evs_raw = EvsRaw(output_file_path) 
    obj_evs_raw.set_crop_area(480, 320, 160, 100)
    with open(bag_file, 'rb') as file:
        chunk = file.read(4)
        if 4 != len(chunk):
            print(f"read {len(chunk)} != 4 Bytes, failed.")
            exit()
        magic_num = struct.unpack('<I', chunk)[0]
        print(f"MAGIC_NUMBER 0x{MAGIC_NUMBER:04X}, magic_num 0x{magic_num:04X}")
        if MAGIC_NUMBER != magic_num:
            exit()
        while True:
            chunk = file.read(24)
            if 24 != len(chunk):
                print(f"read {len(chunk)} != 24 Bytes, failed.")
                break
            nsec, seq_num, u32_size, reversed = struct.unpack('<qQII', chunk)
            chunk = file.read(u32_size * 4)
            if (u32_size * 4) != len(chunk):
                print(f"read {len(chunk)} != {u32_size * 4} Bytes, failed.")
                break
            obj_evs_raw.handle_u32_raw(chunk)
    obj_evs_raw.close_output_file()  

    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        print("Failed to open video file")
    ret, first_frame = cap.read()
    if not ret:
        print("Failed to read the first frame")
        cap.release()
    first_frame_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    template = cv2.imread(args.template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        print("Failed to load template image")
        cap.release()
    top_left, bottom_right = detect_seven_segment_orb(first_frame_gray, template)
    if not top_left or not bottom_right:
        print("Failed to detect the seven-segment display region")
        cap.release()
    print(f"Detected region: Top-left corner: {top_left}, Bottom-right corner: {bottom_right}")
    cap.release()
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        print("Failed to open video file")
    frame_number = 0
    first_change_detected = False
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_number += 1
        roi = frame[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 50, 20])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 50, 20])
        upper_red2 = np.array([180, 255, 255])
        mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        red_area = cv2.bitwise_and(roi, roi, mask=red_mask)
        gray = cv2.cvtColor(red_area, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_sorted = sorted(contours, key=lambda contour: cv2.boundingRect(contour)[0])
        for contour in contours_sorted:
            area = cv2.contourArea(contour)
            if area > 450 and not first_change_detected:
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
                print(f"First change detected at Frame: {frame_number}, Time: {timestamp} ms")
                first_change_detected = True
                break
        if first_change_detected:
            break
    cap.release()
    cv2.destroyAllWindows()
    interval_time = obj_evs_raw.change_timestamp - timestamp/1000.0

    video_path = video_file
    excel_path = excel_path
    subject_id = extract_subject_id(video_path)
    if subject_id is None:
        exit()
    subject_id = str(subject_id).zfill(3)
    df = pd.read_excel(excel_path)
    df["Subject"] = df["Subject"].ffill()
    df["Subject"] = df["Subject"].apply(lambda x: str(int(float(x))).zfill(3) if pd.notna(x) else None)
    df_subject = df[df["Subject"] == subject_id]
    if df_subject.empty:
        exit()

    event_annots = []               
    for index, row in df_subject.iterrows():
        sequence_id = row["num"]
        rgb_start = row["Start time"]
        rgb_peak = row["Peak time"]
        rgb_end = row["Over time"]
        ev_start = int((rgb_start + interval_time) * 1000000) + obj_evs_raw.first_t_us
        ev_peak = int((rgb_peak + interval_time) * 1000000) + obj_evs_raw.first_t_us
        ev_end = int((rgb_end + interval_time) * 1000000) + obj_evs_raw.first_t_us
        if ev_start >= 3600000000:
            ev_start = ev_start - 3600000000
        if ev_peak >= 3600000000:
            ev_peak = ev_peak - 3600000000 
        if ev_end >= 3600000000:
            ev_end = ev_end - 3600000000
    df_event_annots = pd.DataFrame(event_annots)
    output_excel_path = f"event_cam_annotations_{subject_id}.xlsx"
    df_event_annots.to_excel(output_excel_path, index=False)

    event_data_path = output_csv
    excel_path = f"event_cam_annotations_{subject_id}.xlsx"
    output_folder = f"event_clips_subject_{subject_id}"
    os.makedirs(output_folder, exist_ok=True)
    df_events = pd.read_csv(event_data_path, skiprows=1, names=["timestamp", "x", "y", "polarity"])
    df_annots = pd.read_excel(excel_path)
    for idx, row in df_annots.iterrows():
        seq = row["num"]
        t_start = row["start（μs）"]
        t_end = row["over（μs）"]
        df_clip = df_events[(df_events["timestamp"] >= t_start) & (df_events["timestamp"] <= t_end)]
        clip_path = os.path.join(output_folder, f"event_clip_{seq}.csv")
        df_clip.to_csv(clip_path, index=False)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='Evaluating a trained network')
#     set_inference_options(parser)
#     args = parser.parse_args()

#     bag_files = sorted(glob.glob(".bag"))
#     video_files = sorted(glob.glob(".MP4"))

#     bags = {os.path.basename(f)[:3]: f for f in bag_files}
#     videos = {os.path.basename(f)[:3]: f for f in video_files}

#     common_ids = sorted(set(bags.keys()) & set(videos.keys()))

#     for sid in common_ids:
#         bag_file = bags[sid]
#         video_file = videos[sid]
#         output_csv = f".csv"
#         process_one_subject(bag_file, video_file, args.excel_path, args.template_path, output_csv)
    