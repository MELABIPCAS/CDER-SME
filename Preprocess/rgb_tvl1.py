import os
import cv2
import numpy as np
from tqdm import tqdm


def tvl1_ofcalc(start, apex):
    flow = cv2.optflow.DualTVL1OpticalFlow_create()
    if len(start.shape) != 2 or len(apex.shape) != 2:
        return None
    if apex.shape != start.shape:
        apex = cv2.resize(apex, start.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
    of = flow.calc(start, apex, None)
    return of


def minmax_norm(x):
    x_flat = x.reshape(-1)
    x_max = np.max(x)
    x_min = np.min(x)
    if x_max == x_min:
        x_flat *= 0
    else:
        x_flat = (x_flat - x_min) / (x_max - x_min)
    return x_flat.reshape(x.shape)


def calc_os_flow(start, apex, x, y):
    flow = tvl1_ofcalc(start, apex)
    
    u_flow = minmax_norm(flow[:, :, 0] + x) * 255
    v_flow = minmax_norm(flow[:, :, 1] + y) * 255

    ux, uy = np.gradient(flow[:, :, 0] + x)
    vx, vy = np.gradient(flow[:, :, 1] + y)

    os_flow = np.sqrt(ux ** 2 + vy ** 2 + 0.5 * (uy + vx) ** 2)

    return np.concatenate(
        (os_flow.reshape(*os_flow.shape, 1),
         v_flow.reshape(*v_flow.shape, 1),
         u_flow.reshape(*u_flow.shape, 1)),
        axis=2
    )


def flow_to_color(flow):
    fx, fy = flow[..., 0], flow[..., 1]
    magnitude, angle = cv2.cartToPolar(fx, fy, angleInDegrees=True)
    hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = angle / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * 8, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr

def process_crop_sequence(crop_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for seg_folder in sorted(os.listdir(crop_dir)):
        if not seg_folder.startswith("seg_") or not os.path.isdir(os.path.join(crop_dir, seg_folder)):
            continue
        
        seg_dir = os.path.join(crop_dir, seg_folder)
        seg_output_dir = os.path.join(output_dir, seg_folder)
        os.makedirs(seg_output_dir, exist_ok=True)

        img_list = sorted(
            [f for f in os.listdir(seg_dir) if f.lower().endswith((".jpg", ".png"))],
            key=lambda x: int(''.join([c for c in x if c.isdigit()])) or 0
        )

        if len(img_list) < 2:
            continue

        sample_img = cv2.imread(os.path.join(seg_dir, img_list[0]), cv2.IMREAD_GRAYSCALE)
        if sample_img is None:
            continue
        h, w = sample_img.shape
        x, y = np.meshgrid(np.arange(w), np.arange(h))

        start_path = os.path.join(seg_dir, img_list[0])
        apex_path = os.path.join(seg_dir, img_list[-1])

        start_img = cv2.imread(start_path, cv2.IMREAD_GRAYSCALE)
        if start_img is None:
            continue
        apex_img = cv2.imread(apex_path, cv2.IMREAD_GRAYSCALE)
        if apex_img is None:
            continue

        os_flow_img = calc_os_flow(start_img, apex_img, x, y)

        # 保存结果
        np.save(os.path.join(seg_output_dir, "features.npy"), os_flow_img)
