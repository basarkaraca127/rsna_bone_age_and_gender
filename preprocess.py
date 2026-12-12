import os
import cv2
import numpy as np
from tqdm import tqdm


def pad_and_resize(img_path, target_size=1024):
    """Read an image as grayscale, preserve aspect ratio with padding, and resize it."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    h, w = img.shape

    if h == w:
        return cv2.resize(img, (target_size, target_size), interpolation=cv2.INTER_AREA)

    if h > w:
        diff = h - w
        pad_left = diff // 2
        pad_right = diff - pad_left
        padded = cv2.copyMakeBorder(img, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)
    else:
        diff = w - h
        pad_top = diff // 2
        pad_bottom = diff - pad_top
        padded = cv2.copyMakeBorder(img, pad_top, pad_bottom, 0, 0, cv2.BORDER_CONSTANT, value=0)

    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)


def process_dataset(src_dir, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)

    files = [filename for filename in os.listdir(src_dir) if filename.lower().endswith(".png")]
    print(f"[{src_dir}] found {len(files)} images to process.")

    for filename in tqdm(files, desc=f"Processing: {os.path.basename(src_dir)}"):
        src_path = os.path.join(src_dir, filename)
        processed_img = pad_and_resize(src_path, target_size=1024)
        if processed_img is None:
            continue

        base_name = os.path.splitext(filename)[0]
        dest_path = os.path.join(dest_dir, f"{base_name}.npy")
        np.save(dest_path, processed_img.astype(np.uint8))


if __name__ == "__main__":
    train_src = os.path.expanduser("~/rsna_bone_age/boneage-training-dataset/boneage-training-dataset")
    train_dest = os.path.expanduser("~/rsna_bone_age/boneage-training-dataset/boneage-training-dataset-npy")

    test_src = os.path.expanduser("~/rsna_bone_age/boneage-test-dataset/boneage-test-dataset")
    test_dest = os.path.expanduser("~/rsna_bone_age/boneage-test-dataset/boneage-test-dataset-npy")

    if os.path.exists(train_src):
        process_dataset(train_src, train_dest)

    if os.path.exists(test_src):
        process_dataset(test_src, test_dest)

    print("All preprocessing operations completed successfully!")