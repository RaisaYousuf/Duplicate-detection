import os
import json
import shutil
import mediapipe as mp
import numpy as np
from PIL import Image
import streamlit as st
import pickle
from tqdm import tqdm

# ----------------- CONFIG -----------------
JSON_PATH = r"C:\Users\Laptronics.co\Downloads\cleaned_caption.json"
IMAGE_ROOT = r"C:\Users\Laptronics.co\Downloads\Cropped Jewelry Images"
POSE_DUPLICATES_DIR = "pose_duplicates"
WASTE_DIR = "waste"
OUTPUT_JSON = "cleaned_caption.json"
SIMILARITY_THRESHOLD = 0.13  # Can adjust if needed
PROGRESS_FILE = "review_progress.pkl"
TMP_GROUP_PATHS = "tmp_group_paths.json"
TMP_DATASET = "tmp_pose_dataset.json"
# ------------------------------------------

# ----------- Progress save/load -----------
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "rb") as pf:
            progress = pickle.load(pf)
            return progress.get("review_idx", 0), set(progress.get("kept_files", [])), set(progress.get("wasted_files", []))
    return 0, set(), set()

def save_progress(review_idx, kept_files, wasted_files):
    with open(PROGRESS_FILE, "wb") as pf:
        pickle.dump({
            "review_idx": review_idx,
            "kept_files": list(kept_files),
            "wasted_files": list(wasted_files)
        }, pf)

# ----------- Pose extraction & grouping -----------
def extract_hand_pose(image_path):
    mp_hands = mp.solutions.hands
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1) as hands:
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image)
        results = hands.process(image_np)
        if results.multi_hand_landmarks:
            landmarks = results.multi_hand_landmarks[0]
            return np.array([[lm.x, lm.y, lm.z] for lm in landmarks.landmark])
    return None

def normalize_pose(pose):
    if pose is None:
        return None
    pose = pose - pose[0]
    norm = np.linalg.norm(pose)
    if norm == 0:
        return pose
    return pose / norm

def pose_distance(pose1, pose2):
    if pose1 is None or pose2 is None:
        return float("inf")
    return np.linalg.norm(pose1 - pose2)

def group_similar_poses(dataset, threshold):
    groups_by_cat = {}
    for cat in set([item['category'] for item in dataset]):
        items = [item for item in dataset if item['category'] == cat]
        used = set()
        groups = []
        for i, item in enumerate(items):
            if i in used or item["pose"] is None:
                continue
            group = [item]
            used.add(i)
            for j in range(i+1, len(items)):
                if j in used:
                    continue
                dist = pose_distance(item["pose"], items[j]["pose"])
                if dist < threshold:
                    group.append(items[j])
                    used.add(j)
            groups.append(group)
        groups_by_cat[cat] = groups
    return groups_by_cat

def save_review_folders(groups_by_cat):
    if not os.path.exists(POSE_DUPLICATES_DIR):
        os.makedirs(POSE_DUPLICATES_DIR)
    # Clear any old duplicates
    for cat in groups_by_cat:
        cat_dir = os.path.join(POSE_DUPLICATES_DIR, cat)
        if os.path.exists(cat_dir):
            shutil.rmtree(cat_dir)
        os.makedirs(cat_dir, exist_ok=True)
        for idx, group in enumerate(groups_by_cat[cat]):
            if len(group) > 1:
                group_dir = os.path.join(cat_dir, f"group_{idx:03d}")
                os.makedirs(group_dir, exist_ok=True)
                for item in group:
                    src = os.path.join(IMAGE_ROOT, item["source_path"].replace("\\", "/"))
                    if os.path.exists(src):
                        shutil.copy(src, os.path.join(group_dir, os.path.basename(src)))
    # Now also gather *all* group paths for UI review (category/subfolders included)
    all_group_paths = []
    for root, dirs, files in os.walk(POSE_DUPLICATES_DIR):
        for d in dirs:
            group_path = os.path.join(root, d)
            if len([f for f in os.listdir(group_path) if os.path.isfile(os.path.join(group_path, f))]) > 1:
                all_group_paths.append(group_path)
    return all_group_paths

# ----------- Step 1: Detect & group if needed -----------
if not (os.path.exists(TMP_DATASET) and os.path.exists(TMP_GROUP_PATHS)):
    st.write("Detecting pose duplicates...")
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    prog_bar = st.progress(0)
    for idx, item in enumerate(dataset):
        source_path = item["source_path"].replace("\\", "/")
        full_path = os.path.join(IMAGE_ROOT, source_path)
        item["pose"] = normalize_pose(extract_hand_pose(full_path))
        if idx % 10 == 0 or idx == len(dataset)-1:
            prog_bar.progress((idx+1)/len(dataset))
    groups_by_cat = group_similar_poses(dataset, SIMILARITY_THRESHOLD)
    all_group_paths = save_review_folders(groups_by_cat)
    for item in dataset:
        if "pose" in item: item.pop("pose")
    with open(TMP_DATASET, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    with open(TMP_GROUP_PATHS, "w", encoding="utf-8") as f:
        json.dump(all_group_paths, f, ensure_ascii=False, indent=2)
    st.success("[✔] Duplicate groups ready for review in pose_duplicates/.")
else:
    st.write("Pose duplicates already detected. Launching UI...")

# ----------- UI Review Function -----------
def review_ui():
    st.set_page_config(layout="centered")
    st.title("Duplicate Pose Group Review")
    st.markdown("**KEEP:** keep 1st image (others go to waste, are removed from JSON).<br>**SKIP:** nothing moves, all stay in JSON.", unsafe_allow_html=True)

    with open(TMP_DATASET, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    with open(TMP_GROUP_PATHS, "r", encoding="utf-8") as f:
        all_group_paths = json.load(f)

    if "initialized" not in st.session_state:
        idx, kept, wasted = load_progress()
        st.session_state.review_idx = idx
        st.session_state.kept_files = set(kept)
        st.session_state.wasted_files = set(wasted)
        st.session_state.initialized = True

    st.session_state.kept_files = set(st.session_state.kept_files)
    st.session_state.wasted_files = set(st.session_state.wasted_files)

    total = len(all_group_paths)
    if total == 0:
        st.success("No duplicate groups found! Dataset already unique.")
        return

    idx = st.session_state.review_idx
    if idx >= total:
        st.success("Review complete. Please click Finish & Save.")
        if st.button("Finish & Save"):
            with open(JSON_PATH, "r", encoding="utf-8") as f:
                original_dataset = json.load(f)
            cleaned = []
            wasted_fnames = st.session_state.wasted_files
            already_kept = set()
            for item in original_dataset:
                fname = os.path.basename(item["source_path"])
                if fname not in wasted_fnames and fname not in already_kept:
                    cleaned.append(item)
                    already_kept.add(fname)
            if not os.path.exists(WASTE_DIR): os.makedirs(WASTE_DIR)
            for item in original_dataset:
                fname = os.path.basename(item["source_path"])
                if fname in wasted_fnames:
                    img_path = os.path.join(IMAGE_ROOT, item["source_path"].replace("\\", "/"))
                    if os.path.exists(img_path):
                        shutil.move(img_path, os.path.join(WASTE_DIR, fname))
            with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                json.dump(cleaned, f, ensure_ascii=False, indent=2)
            if os.path.exists(PROGRESS_FILE): os.remove(PROGRESS_FILE)
            st.success(f"All done! Output: {OUTPUT_JSON}. Wasted images moved to: {WASTE_DIR}")
            st.stop()
        return

    group_path = all_group_paths[idx]
    images = [f for f in os.listdir(group_path) if os.path.isfile(os.path.join(group_path, f))]
    st.markdown(f"**Group {idx+1} / {total}** — `{os.path.relpath(group_path, POSE_DUPLICATES_DIR)}`")
    cols = st.columns(len(images))
    for i, img in enumerate(images):
        with cols[i]:
            img_path = os.path.join(group_path, img)
            st.image(img_path, caption=img)
            info = next((item for item in dataset if os.path.basename(item["source_path"]) == img), None)
            if info:
                st.code(json.dumps(info, indent=2, ensure_ascii=False), language="json")

    keep_btn, skip_btn = st.columns([1,1])
    with keep_btn:
        if st.button("✅ KEEP GROUP (keep 1st image)", key=f"keep_{idx}"):
            img0 = images[0]
            st.session_state.kept_files.add(img0)
            for im in images[1:]:
                st.session_state.wasted_files.add(im)
            st.session_state.review_idx += 1
            save_progress(st.session_state.review_idx, st.session_state.kept_files, st.session_state.wasted_files)
            st.experimental_rerun()
    with skip_btn:
        if st.button("❌ SKIP GROUP (all images in output JSON, none moved)", key=f"skip_{idx}"):
            st.session_state.review_idx += 1
            save_progress(st.session_state.review_idx, st.session_state.kept_files, st.session_state.wasted_files)
            st.experimental_rerun()

    nav_prev, nav_next = st.columns([1,1])
    with nav_prev:
        if st.button("⬅️ Previous", disabled=idx==0, key=f"prev_{idx}"):
            if idx > 0: st.session_state.review_idx -= 1
            save_progress(st.session_state.review_idx, st.session_state.kept_files, st.session_state.wasted_files)
            st.experimental_rerun()
    with nav_next:
        if st.button("Next ➡️", disabled=idx==total-1, key=f"next_{idx}"):
            if idx < total-1: st.session_state.review_idx += 1
            save_progress(st.session_state.review_idx, st.session_state.kept_files, st.session_state.wasted_files)
            st.experimental_rerun()

# ========== Step 3: Run UI ==========
if __name__ == "__main__":
    review_ui()
