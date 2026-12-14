import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------
# PhytoScan - Single-Screen Botanical Leaf Disease Check (EN / BN)
# Put app.py, best_model_segmented.pth, model_metrics.json, and
# class_prototypes.pt in the same folder, then run:
#     streamlit run app.py
# ---------------------------------------------------------------
st.set_page_config(
    page_title="PhytoScan | Botanical Leaf Check",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model_segmented.pth")
METRICS_PATH = os.path.join(BASE_DIR, "model_metrics.json")
PROTOTYPES_PATH = os.path.join(BASE_DIR, "class_prototypes.pt")

CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___healthy",
    "Tomato_Early_blight",
    "Tomato_healthy",
]

DEFAULT_EVAL_METRICS = {
    "overall": {
        "accuracy": 99.20,
        "precision": 99.30,
        "recall": 99.25,
        "f1_score": 99.27,
    },
    "per_class": {
        "Potato___Early_blight": {"precision": 99.49, "recall": 98.00, "f1": 98.74},
        "Potato___healthy": {"precision": 100.00, "recall": 100.00, "f1": 100.00},
        "Tomato_Early_blight": {"precision": 98.02, "recall": 99.00, "f1": 98.51},
        "Tomato_healthy": {"precision": 99.69, "recall": 100.00, "f1": 99.84},
    },
}

UI_TEXT = {
    "en": {
        "subtitle": "Botanical Leaf Health & Early Blight Check",
        "specialist_tag": "🍃 PhytoCNN &bull; Potato & Tomato Specialist",
        "sidebar_specimen": "### 🌿 Leaf Specimen",
        "upload_opt": "Upload Photo",
        "camera_opt": "Use Camera",
        "sidebar_settings": "### Settings",
        "conf_limit": "Confidence Limit",
        "match_limit": "Leaf Match Limit (Potato/Tomato)",
        "show_raw": "Show raw numbers",
        "metrics_exp": "Test Metrics (Acc / P / R / F1)",
        "guide_head": "🌿 Botanical Scan Guide",
        "guide_title": "Select or capture a Potato or Tomato leaf in the sidebar",
        "guide_desc": "Your complete leaf analysis appears right here on one screen:",
        "guide_items": [
            "<strong>Leaf Cut-out & Focus Map:</strong> Separates the leaf from the background and highlights key leaf spots.",
            "<strong>Plant Verification:</strong> Compares leaf features against Potato and Tomato profiles to flag other plants.",
            "<strong>Health & Blight Check:</strong> Detects Early Blight versus healthy Potato or Tomato leaves.",
            "<strong>Model Test Metrics:</strong> Displays Accuracy, Precision, Recall, and F1 Score at a glance.",
        ],
        "bench_head": "🍃 Model Evaluation Benchmark",
        "col1_head": "🌿 1. Leaf Image & Focus Map",
        "col2_head": "🍃 2. Diagnosis & Plant Care",
        "col3_head": "🌿 3. Scores & Test Metrics",
        "orig_cap": "Original",
        "mask_cap": "Mask",
        "input_cap": "Model Input (224x224)",
        "heat_cap": "Focus Heatmap",
        "invalid_pill": "INVALID SPECIMEN",
        "invalid_title": "Not a Valid Leaf Photo",
        "other_pill": "OTHER PLANT DETECTED",
        "other_title": "Not a Potato or Tomato Plant",
        "other_plant_val": "Other Plant",
        "unsure_pill": "LOW CONFIDENCE",
        "unsure_prefix": "Unsure - Closest:",
        "kpi_match": "Leaf Match",
        "kpi_conf": "Confidence",
        "kpi_plant": "Plant",
        "kpi_speed": "Speed",
        "todo_head": "What You Should Do",
        "other_actions": [
            "Upload a leaf from a <strong>Potato</strong> or <strong>Tomato</strong> plant to check for Early Blight.",
            "If this is a Potato or Tomato leaf with unusual lighting, retake the photo on a plain background or adjust the <strong>Leaf Match Limit</strong> slider in the sidebar.",
        ],
        "tab_scores": "Class Scores",
        "tab_eval": "Acc / P / R / F1",
        "tab_export": "Details & JSON",
        "perf_head": "Model Test Performance",
        "acc": "Accuracy",
        "prec": "Precision",
        "rec": "Recall",
        "f1": "F1 Score",
        "dl_btn": "Download Report (JSON)",
    },
    "bn": {
        "subtitle": "উদ্ভিদের পাতার স্বাস্থ্য ও আগাম ধসা (Early Blight) নির্ণয়",
        "specialist_tag": "🍃 PhytoCNN &bull; আলু ও টমেটো পাতা বিশেষজ্ঞ",
        "sidebar_specimen": "### 🌿 পাতার নমুনা",
        "upload_opt": "ছবি আপলোড করুন",
        "camera_opt": "ক্যামেরা ব্যবহার করুন",
        "sidebar_settings": "### সেটিংস",
        "conf_limit": "নিশ্চয়তার সীমা (Confidence)",
        "match_limit": "পাতার মিল সীমা (আলু/টমেটো)",
        "show_raw": "মূল স্কোর দেখান",
        "metrics_exp": "মডেল টেস্ট ফলাফল (Acc / P / R / F1)",
        "guide_head": "🌿 পাতা পরীক্ষার নির্দেশিকা",
        "guide_title": "বাম পাশের মেনু থেকে আলু বা টমেটো পাতার ছবি দিন",
        "guide_desc": "সম্পূর্ণ ফলাফল এই এক স্ক্রিনেই দেখা যাবে:",
        "guide_items": [
            "<strong>পাতা পৃথকীকরণ ও ফোকাস ম্যাপ:</strong> পাতাকে পেছনের অংশ থেকে আলাদা করে রোগাক্রান্ত দাগ চিহ্নিত করে।",
            "<strong>গাছ যাচাইকরণ:</strong> আলু বা টমেটো ছাড়া অন্য কোনো গাছের পাতা হলে তা শনাক্ত করে।",
            "<strong>রোগ ও সুস্থতা পরীক্ষা:</strong> সুস্থ পাতা এবং আগাম ধসা (Early Blight) রোগ নির্ণয় করে।",
            "<strong>মডেল দক্ষতা:</strong> Accuracy, Precision, Recall এবং F1 স্কোর একনজরে দেখায়।",
        ],
        "bench_head": "🍃 মডেল মূল্যায়ন ফলাফল",
        "col1_head": "🌿 ১. পাতার ছবি ও ফোকাস ম্যাপ",
        "col2_head": "🍃 ২. রোগ নির্ণয় ও পরিচর্যা",
        "col3_head": "🌿 ৩. স্কোর ও টেস্ট ফলাফল",
        "orig_cap": "মূল ছবি",
        "mask_cap": "মাস্ক",
        "input_cap": "মডেল ইনপুট (224x224)",
        "heat_cap": "ফোকাস হিটম্যাপ",
        "invalid_pill": "অকার্যকর ছবি",
        "invalid_title": "সঠিক পাতার ছবি নয়",
        "other_pill": "অন্য গাছের পাতা",
        "other_title": "এটি আলু বা টমেটো গাছের পাতা নয়",
        "other_plant_val": "অন্য গাছ",
        "unsure_pill": "কম নিশ্চয়তা",
        "unsure_prefix": "অনিশ্চিত - সম্ভাব্য:",
        "kpi_match": "পাতার মিল",
        "kpi_conf": "নিশ্চয়তা",
        "kpi_plant": "গাছ",
        "kpi_speed": "সময়",
        "todo_head": "আপনার করণীয়",
        "other_actions": [
            "আগাম ধসা রোগ পরীক্ষার জন্য শুধুমাত্র <strong>আলু</strong> বা <strong>টমেটো</strong> গাছের পাতার ছবি আপলোড করুন।",
            "যদি এটি আলু বা টমেটো পাতা হয়ে থাকে, তবে পরিষ্কার আলোতে একরঙা পটভূমিতে আবার ছবি তুলুন বা সাইডবারের <strong>পাতার মিল সীমা</strong> সামান্য কমান।",
        ],
        "tab_scores": "শ্রেণি স্কোর",
        "tab_eval": "Acc / P / R / F1",
        "tab_export": "বিস্তারিত ও JSON",
        "perf_head": "মডেল টেস্ট পারফরম্যান্স",
        "acc": "Accuracy",
        "prec": "Precision",
        "rec": "Recall",
        "f1": "F1 Score",
        "dl_btn": "রিপোর্ট ডাউনলোড (JSON)",
    },
}

CLASS_META = {
    "en": {
        "Potato___Early_blight": {
            "display": "Potato - Early Blight",
            "plant": "Potato",
            "status": "Diseased",
            "badge": "EARLY BLIGHT FOUND",
            "summary": "Dark brown round spots found on the leaf.",
            "actions": [
                "Remove damaged leaves and destroy them; do not leave them on the ground.",
                "Water the soil at the plant base and keep the leaves dry.",
                "Leave space between plants so air moves freely.",
                "Plant potato or tomato in a new spot next season.",
                "Ask your local agriculture officer for the right treatment.",
            ],
        },
        "Tomato_Early_blight": {
            "display": "Tomato - Early Blight",
            "plant": "Tomato",
            "status": "Diseased",
            "badge": "EARLY BLIGHT FOUND",
            "summary": "Dark brown spots with yellow rings found on the leaf.",
            "actions": [
                "Cut off damaged lower leaves so the disease does not spread up.",
                "Cover soil at the plant base with straw or mulch to stop soil splash.",
                "Water at the root in the morning instead of wetting the leaves.",
                "Clean cutting tools with alcohol after touching sick plants.",
                "Ask your local agriculture officer which safe spray to use.",
            ],
        },
        "Potato___healthy": {
            "display": "Potato - Healthy",
            "plant": "Potato",
            "status": "Healthy",
            "badge": "HEALTHY FOLIAGE",
            "summary": "The leaf is green and clean with no early blight spots.",
            "actions": [
                "Check plants every few days to catch any new spots early.",
                "Keep watering and feeding the plants normally.",
                "Remove weeds around the plants to keep pests away.",
            ],
        },
        "Tomato_healthy": {
            "display": "Tomato - Healthy",
            "plant": "Tomato",
            "status": "Healthy",
            "badge": "HEALTHY FOLIAGE",
            "summary": "The leaf looks healthy and free from early blight spots.",
            "actions": [
                "Check leaves every week, especially in warm and humid weather.",
                "Water at the base and use sticks to support the plant.",
                "Give balanced fertilizer so the plant stays strong.",
            ],
        },
    },
    "bn": {
        "Potato___Early_blight": {
            "display": "আলু - আগাম ধসা রোগ (Early Blight)",
            "plant": "আলু",
            "status": "Diseased",
            "badge": "আগাম ধসা রোগ শনাক্ত",
            "summary": "পাতায় গাঢ় বাদামি রঙের গোলাকার দাগ দেখা যাচ্ছে।",
            "actions": [
                "আক্রান্ত পাতাগুলো গাছ থেকে ছিঁড়ে পুড়িয়ে বা মাটিতে পুঁতে ফেলুন; জমিতে ফেলে রাখবেন না।",
                "পাতা না ভিজিয়ে সরাসরি গাছের গোড়ার মাটিতে সেচ দিন।",
                "গাছের মাঝে পর্যাপ্ত ফাঁকা জায়গা রাখুন যাতে বাতাস চলাচল করতে পারে।",
                "পরবর্তী মৌসুমে একই জমিতে আলু বা টমেটো চাষ না করে শস্য পর্যায় অনুসরণ করুন।",
                "সঠিক ছত্রাকনাশক ব্যবহারের জন্য স্থানীয় কৃষি কর্মকর্তার পরামর্শ নিন।",
            ],
        },
        "Tomato_Early_blight": {
            "display": "টমেটো - আগাম ধসা রোগ (Early Blight)",
            "plant": "টমেটো",
            "status": "Diseased",
            "badge": "আগাম ধসা রোগ শনাক্ত",
            "summary": "পাতায় হলুদ বলয়যুক্ত গাঢ় বাদামি দাগ দেখা যাচ্ছে।",
            "actions": [
                "নিচের দিকের আক্রান্ত পাতাগুলো কেটে ফেলুন যাতে রোগ উপরের পাতায় না ছড়ায়।",
                "মাটি থেকে পানির ছিটা ঠেকাতে গাছের গোড়ায় খড় বা মালচিং ব্যবহার করুন।",
                "সকালবেলা সরাসরি গাছের গোড়ায় পানি দিন, পাতায় পানি দেবেন না।",
                "আক্রান্ত গাছ ছাঁটাইয়ের পর কাঁচি বা ব্লেড অ্যালকোহল দিয়ে জীবাণুমুক্ত করুন।",
                "নিরাপদ স্প্রে নির্বাচনের জন্য স্থানীয় কৃষি অফিসারের পরামর্শ নিন।",
            ],
        },
        "Potato___healthy": {
            "display": "আলু - সুস্থ পাতা",
            "plant": "আলু",
            "status": "Healthy",
            "badge": "সুস্থ পাতা",
            "summary": "পাতাটি সবুজ ও সতেজ আছে; আগাম ধসা রোগের কোনো দাগ নেই।",
            "actions": [
                "নতুন কোনো দাগ দেখা দেয় কি না তা জানতে কয়েক দিন পরপর গাছ পর্যবেক্ষণ করুন।",
                "নিয়মিত পরিমিত সেচ ও সুষম সার প্রয়োগ অব্যাহত রাখুন।",
                "পোকামাকড় দূরে রাখতে জমির আগাছা পরিষ্কার রাখুন।",
            ],
        },
        "Tomato_healthy": {
            "display": "টমেটো - সুস্থ পাতা",
            "plant": "টমেটো",
            "status": "Healthy",
            "badge": "সুস্থ পাতা",
            "summary": "পাতাটি সম্পূর্ণ সুস্থ এবং আগাম ধসা রোগমুক্ত।",
            "actions": [
                "বিশেষ করে গরম ও আর্দ্র আবহাওয়ায় প্রতি সপ্তাহে পাতা পরীক্ষা করুন।",
                "গাছের গোড়ায় পানি দিন এবং গাছ সোজা রাখতে খুঁটি ব্যবহার করুন।",
                "গাছের রোগ প্রতিরোধ ক্ষমতা বাড়াতে সুষম সার দিন।",
            ],
        },
    },
}

TARGET_SIZE = (224, 224)
IMG_SIZE = 224
MEAN, STD = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

# ---------------- Botanical Single-Screen Styling (With Bangla Font) ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Bengali:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Noto Sans Bengali', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at top right, #132a1f 0%, #0b1812 55%, #08120d 100%);
        color: #ecfdf5;
    }

    section[data-testid="stSidebar"] {
        background-color: #0c1d15 !important;
        border-right: 1px solid rgba(110, 231, 183, 0.14);
    }

    header[data-testid="stHeader"] {
        height: 2rem;
        background: transparent;
    }

    .block-container {
        padding-top: 1.65rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.4rem !important;
        padding-right: 1.4rem !important;
        max-width: 100% !important;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 0.9rem;
    }

    .botanical-header {
        background: linear-gradient(125deg, #112b1f 0%, #193c2c 55%, #1f4b37 100%);
        border: 1px solid rgba(110, 231, 183, 0.25);
        border-radius: 12px;
        padding: 0.65rem 1.15rem;
        margin-bottom: 0.75rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    }
    .botanical-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f0fdf4;
        letter-spacing: -0.01em;
    }
    .botanical-sub {
        font-size: 0.82rem;
        color: #a7f3d0;
    }
    .botanical-tag {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(110, 231, 183, 0.3);
        color: #6ee7b7;
        padding: 0.24rem 0.75rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
    }

    .moss-panel {
        background: rgba(19, 42, 31, 0.68);
        border: 1px solid rgba(110, 231, 183, 0.16);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
    }
    .moss-heading {
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6ee7b7;
        margin: 0 0 0.5rem 0;
    }

    .leaf-card {
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
        border: 1px solid;
    }
    .leaf-healthy {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18) 0%, rgba(6, 78, 59, 0.28) 100%);
        border-color: rgba(52, 211, 153, 0.45);
    }
    .leaf-diseased {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.18) 0%, rgba(127, 29, 29, 0.26) 100%);
        border-color: rgba(248, 113, 113, 0.45);
    }
    .leaf-unsure {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.18) 0%, rgba(120, 53, 15, 0.26) 100%);
        border-color: rgba(251, 191, 36, 0.45);
    }
    .leaf-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }
    .pill-healthy { background: rgba(52, 211, 153, 0.22); color: #6ee7b7; }
    .pill-diseased { background: rgba(248, 113, 113, 0.22); color: #fca5a5; }
    .pill-unsure { background: rgba(251, 191, 36, 0.22); color: #fde68a; }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.48rem;
        margin-bottom: 0.6rem;
    }
    .kpi-box {
        background: rgba(11, 24, 18, 0.65);
        border: 1px solid rgba(110, 231, 183, 0.14);
        border-radius: 9px;
        padding: 0.48rem 0.6rem;
    }
    .kpi-lbl {
        font-size: 0.69rem;
        color: #9ca3af;
        margin-bottom: 0.12rem;
    }
    .kpi-num {
        font-size: 1.02rem;
        font-weight: 700;
        color: #ecfdf5;
    }

    .score-row { margin-bottom: 0.55rem; }
    .score-top {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        color: #e2e8f0;
        margin-bottom: 0.2rem;
    }
    .bar-bg {
        width: 100%;
        height: 7px;
        background: rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        border-radius: 999px;
    }

    .botanical-list {
        margin: 0;
        padding-left: 1.15rem;
        font-size: 0.81rem;
        line-height: 1.46;
        color: #d1fae5;
    }
    .botanical-list li { margin-bottom: 0.28rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- Load Evaluation Metrics & Prototypes ----------------
def get_eval_metrics():
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f), True
        except Exception:
            pass
    return DEFAULT_EVAL_METRICS, False


@st.cache_resource
def load_prototypes():
    if os.path.exists(PROTOTYPES_PATH):
        try:
            protos = torch.load(PROTOTYPES_PATH, map_location="cpu")
            return F.normalize(protos, dim=1)
        except Exception:
            pass
    return None


# ---------------- Image Processing (Same as Training) ----------------
def make_square_256(image_bgr):
    h, w = image_bgr.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    squared = cv2.copyMakeBorder(
        image_bgr, top, bottom, left, right, cv2.BORDER_REPLICATE
    )
    return cv2.resize(squared, (256, 256), interpolation=cv2.INTER_AREA)


def segment_leaf_detailed(image_bgr):
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)

    rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    green_mask = (((g > r) & (g > b) & (g > 30)) * 255).astype(np.uint8)

    sat = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 1]
    otsu_thresh, sat_mask = cv2.threshold(
        sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, threshold1=50, threshold2=150)

    combined = cv2.bitwise_or(cv2.bitwise_or(green_mask, sat_mask), edges)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_mask = np.zeros(gray.shape, dtype=np.uint8)
    morph_opened_used = False

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(leaf_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        opened = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, open_kernel)
        if cv2.countNonZero(opened) > 0.5 * cv2.countNonZero(leaf_mask):
            leaf_mask = opened
            morph_opened_used = True
    else:
        leaf_mask = green_mask

    segmented = cv2.bitwise_and(image_bgr, image_bgr, mask=leaf_mask)
    segmented_224 = cv2.resize(segmented, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    mask_224 = cv2.resize(leaf_mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

    coverage_pct = float(np.count_nonzero(mask_224) / mask_224.size * 100.0)
    details = {
        "shapes_found": len(contours),
        "color_cutoff": float(otsu_thresh),
        "edge_cleanup_used": morph_opened_used,
        "leaf_area_percent": round(coverage_pct, 2),
        "background_removed_percent": round(100.0 - coverage_pct, 2),
    }
    return segmented_224, mask_224, details


def validate_leaf_image(segmented_bgr, mask_224, lang="en"):
    total_pixels = mask_224.size
    fg_pixels = np.count_nonzero(mask_224)
    coverage = fg_pixels / total_pixels

    if coverage < 0.08:
        msg = (
            f"পাতার অংশটি অনেক ছোট ({coverage:.1%})। একটি পাতার আরও কাছ থেকে ছবি তুলুন।"
            if lang == "bn"
            else f"Leaf area is too small ({coverage:.1%}). Move closer to one single leaf."
        )
        return False, msg

    if coverage > 0.85:
        msg = (
            f"পাতার অংশটি অনেক বড় ({coverage:.1%})। পরিষ্কার পটভূমিতে একটি পাতা রাখুন।"
            if lang == "bn"
            else f"Foreground is too large ({coverage:.1%}). Place one leaf on a plain background."
        )
        return False, msg

    hsv = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2HSV)
    fg_mask = mask_224 > 0
    hue = hsv[:, :, 0][fg_mask]
    sat = hsv[:, :, 1][fg_mask]

    leaf_color_pixels = np.sum((hue >= 15) & (hue <= 95) & (sat >= 30))
    leaf_color_ratio = leaf_color_pixels / max(fg_pixels, 1)

    if leaf_color_ratio < 0.25:
        msg = (
            f"পাতার স্বাভাবিক রঙ পাওয়া যায়নি ({leaf_color_ratio:.1%})। আসল পাতার ছবি দিন।"
            if lang == "bn"
            else f"Not enough leaf color found ({leaf_color_ratio:.1%}). Upload a real leaf photo."
        )
        return False, msg

    rgb_fg = segmented_bgr[fg_mask]
    unique_colors_ratio = len(np.unique(rgb_fg.reshape(-1, 3), axis=0)) / max(
        fg_pixels, 1
    )
    if unique_colors_ratio < 0.05:
        msg = (
            "এটি আসল পাতার ছবির বদলে চার্ট বা স্ক্রিনশট মনে হচ্ছে।"
            if lang == "bn"
            else "This looks like a chart, drawing, or screenshot instead of a real leaf."
        )
        return False, msg

    return True, "Valid leaf photo."


def jpeg_roundtrip(image_bgr):
    ok, buf = cv2.imencode(".jpg", image_bgr)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else image_bgr


# ---------------- Model, Prototype Similarity & Attention Map ----------------
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class PhytoCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        cfg = [32, 32, "M", 64, 64, "M", 128, 128, "M", 256, 256, "M", 256, 256, "M"]
        layers, in_ch = [], 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers.append(conv_block(in_ch, v))
                in_ch = v
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


@st.cache_resource
def load_model():
    model = PhytoCNN(len(CLASS_NAMES))
    state = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    return model, total_params


eval_tf = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


def run_prediction(segmented_bgr, prototypes=None):
    model, _ = load_model()
    rgb = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2RGB)
    x = eval_tf(Image.fromarray(rgb)).unsqueeze(0)

    activations = []
    gradients = []

    target_layer = model.features[-2]
    fwd_hook = target_layer.register_forward_hook(
        lambda m, inp, out: activations.append(out)
    )
    bwd_hook = target_layer.register_full_backward_hook(
        lambda m, grad_in, grad_out: gradients.append(grad_out[0])
    )

    t0 = time.perf_counter()
    model.zero_grad()
    pooled = model.pool(model.features(x))
    raw_scores = model.classifier(pooled)
    probs_tensor = torch.softmax(raw_scores, dim=1)[0]
    top_idx = int(torch.argmax(probs_tensor).item())

    leaf_match_score = None
    if prototypes is not None:
        feat_vec = F.normalize(pooled.detach().flatten(1), dim=1)
        sims = torch.matmul(feat_vec, prototypes.T)[0]
        leaf_match_score = float(torch.max(sims).item())

    raw_scores[0, top_idx].backward()
    model_ms = (time.perf_counter() - t0) * 1000.0

    fwd_hook.remove()
    bwd_hook.remove()

    act = activations[0].detach().numpy()[0]
    grad = gradients[0].detach().numpy()[0]
    weights = np.mean(grad, axis=(1, 2))
    cam = np.zeros(act.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * act[i]
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_resized = cv2.resize(cam, TARGET_SIZE)
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    focus_bgr = cv2.addWeighted(segmented_bgr, 0.58, heatmap_bgr, 0.42, 0)
    focus_rgb = cv2.cvtColor(focus_bgr, cv2.COLOR_BGR2RGB)

    probs = probs_tensor.detach().numpy()
    logits = raw_scores.detach().numpy()[0]
    return probs, logits, focus_rgb, round(model_ms, 2), leaf_match_score


if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found at {MODEL_PATH}. Put best_model_segmented.pth in the same folder as app.py."
    )
    st.stop()

model, total_params = load_model()
eval_metrics, _ = get_eval_metrics()
prototypes = load_prototypes()

# ---------------- Sidebar: Language Switch + Input + Settings ----------------
with st.sidebar:
    lang_choice = st.radio(
        "Language / ভাষা",
        ["English", "বাংলা"],
        horizontal=True,
        label_visibility="collapsed",
    )
    lang = "bn" if lang_choice == "বাংলা" else "en"
    t = UI_TEXT[lang]
    meta_dict = CLASS_META[lang]

    st.markdown(t["sidebar_specimen"])
    in_mode = st.radio(
        "Input Source",
        [t["upload_opt"], t["camera_opt"]],
        horizontal=True,
        label_visibility="collapsed",
    )
    uploaded = None
    captured = None
    if in_mode == t["upload_opt"]:
        uploaded = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
    else:
        captured = st.camera_input("Take a leaf photo", label_visibility="collapsed")

    st.divider()
    st.markdown(t["sidebar_settings"])
    threshold = st.slider(t["conf_limit"], 0.50, 0.98, 0.80, 0.02)

    if prototypes is not None:
        match_limit = st.slider(t["match_limit"], 0.40, 0.90, 0.65, 0.02)
    else:
        match_limit = 0.65

    show_raw_scores = st.toggle(t["show_raw"], value=True)

    with st.expander(t["metrics_exp"], expanded=False):
        acc_val = st.number_input(
            "Accuracy (%)", 0.0, 100.0, float(eval_metrics["overall"]["accuracy"]), 0.01
        )
        prec_val = st.number_input(
            "Precision (%)", 0.0, 100.0, float(eval_metrics["overall"]["precision"]), 0.01
        )
        rec_val = st.number_input(
            "Recall (%)", 0.0, 100.0, float(eval_metrics["overall"]["recall"]), 0.01
        )
        f1_val = st.number_input(
            "F1 Score (%)", 0.0, 100.0, float(eval_metrics["overall"]["f1_score"]), 0.01
        )
        eval_metrics["overall"] = {
            "accuracy": acc_val,
            "precision": prec_val,
            "recall": rec_val,
            "f1_score": f1_val,
        }

    st.caption(f"PhytoCNN ({total_params:,} params) | Potato & Tomato Leaf Model")

# ---------------- Top Botanical Banner ----------------
st.markdown(
    f"""
    <div class="botanical-header">
        <div>
            <span class="botanical-title">🌿 PhytoScan</span>
            <span class="botanical-sub"> &nbsp;|&nbsp; {t['subtitle']}</span>
        </div>
        <div class="botanical-tag">{t['specialist_tag']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

active_file = captured if captured is not None else uploaded
source_name = (
    "Camera Photo"
    if captured is not None
    else (f"Uploaded ({uploaded.name})" if uploaded is not None else None)
)

# ---------------- Main Single-Screen Botanical Workspace ----------------
if active_file is None:
    c1, c2 = st.columns([1.2, 1.0], gap="medium")
    with c1:
        guide_li = "".join(f"<li>{item}</li>" for item in t["guide_items"])
        st.markdown(
            f"""
            <div class="moss-panel">
                <div class="moss-heading">{t['guide_head']}</div>
                <h3 style="margin:0 0 0.5rem 0; font-size:1.12rem; color:#f0fdf4;">{t['guide_title']}</h3>
                <p style="font-size:0.86rem; color:#a7f3d0; margin-bottom:0.75rem;">{t['guide_desc']}</p>
                <ul class="botanical-list">{guide_li}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        ov = eval_metrics["overall"]
        st.markdown(
            f"""
            <div class="moss-panel">
                <div class="moss-heading">{t['bench_head']}</div>
                <div class="kpi-grid" style="grid-template-columns: repeat(2, 1fr);">
                    <div class="kpi-box"><div class="kpi-lbl">{t['acc']}</div><div class="kpi-num">{ov['accuracy']:.2f}%</div></div>
                    <div class="kpi-box"><div class="kpi-lbl">{t['prec']}</div><div class="kpi-num">{ov['precision']:.2f}%</div></div>
                    <div class="kpi-box"><div class="kpi-lbl">{t['rec']}</div><div class="kpi-num">{ov['recall']:.2f}%</div></div>
                    <div class="kpi-box"><div class="kpi-lbl">{t['f1']}</div><div class="kpi-num">{ov['f1_score']:.2f}%</div></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    t_start = time.perf_counter()
    pil_img = Image.open(active_file).convert("RGB")
    orig_w, orig_h = pil_img.size
    original_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    square_256 = make_square_256(original_bgr)
    segmented_raw, leaf_mask_224, seg_details = segment_leaf_detailed(square_256)
    segmented_final = jpeg_roundtrip(segmented_raw)
    prep_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    is_leaf, leaf_message = validate_leaf_image(segmented_final, leaf_mask_224, lang)

    if not is_leaf:
        st.markdown(
            f"""
            <div class="leaf-card leaf-unsure">
                <span class="leaf-pill pill-unsure">{t['invalid_pill']}</span>
                <div style="font-size:1.12rem; font-weight:700; color:#fef3c7;">{t['invalid_title']}</div>
                <div style="font-size:0.86rem; margin-top:0.2rem; color:#fde68a;">{leaf_message}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        i1, i2, i3 = st.columns(3, gap="medium")
        i1.image(pil_img, caption=t["orig_cap"], use_container_width=True)
        i2.image(leaf_mask_224, caption=t["mask_cap"], use_container_width=True)
        i3.image(
            cv2.cvtColor(segmented_final, cv2.COLOR_BGR2RGB),
            caption=t["input_cap"],
            use_container_width=True,
        )
        st.stop()

    probs, raw_scores, focus_rgb, model_ms, leaf_match_score = run_prediction(
        segmented_final, prototypes
    )
    ranked = np.argsort(probs)[::-1]
    top_idx = int(ranked[0])
    second_idx = int(ranked[1])

    top_class = CLASS_NAMES[top_idx]
    top_conf = float(probs[top_idx])
    second_conf = float(probs[second_idx])
    score_gap = top_conf - second_conf
    top2_sum = top_conf + second_conf

    high_certainty_match = (
        ((top_conf >= 0.92) and (score_gap >= 0.85))
        or ((top2_sum >= 0.95) and (leaf_match_score is not None and leaf_match_score >= 0.58))
    )
    is_other_plant = (leaf_match_score is not None) and (
        (leaf_match_score < 0.50)
        or ((leaf_match_score < match_limit) and not high_certainty_match)
    )
    is_unsure = (not is_other_plant) and (top_conf < threshold)
    meta = meta_dict[top_class]
    ov = eval_metrics["overall"]

    # ---------------- 3-Column Botanical Dashboard ----------------
    col_visual, col_diag, col_metrics = st.columns([1.05, 1.25, 1.1], gap="medium")

    with col_visual:
        st.markdown(f'<div class="moss-heading">{t["col1_head"]}</div>', unsafe_allow_html=True)
        v1, v2 = st.columns(2, gap="small")
        with v1:
            st.image(pil_img, use_container_width=True)
            st.caption(f"{t['orig_cap']} ({orig_w}x{orig_h})")
            st.image(cv2.cvtColor(segmented_final, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption(t["input_cap"])
        with v2:
            st.image(leaf_mask_224, use_container_width=True)
            st.caption(f"{t['mask_cap']} ({seg_details['leaf_area_percent']}%)")
            st.image(focus_rgb, use_container_width=True)
            st.caption(t["heat_cap"])

    with col_diag:
        st.markdown(f'<div class="moss-heading">{t["col2_head"]}</div>', unsafe_allow_html=True)

        if is_other_plant:
            other_desc = (
                f"আলু/টমেটো পাতার সাথে মিল {leaf_match_score:.1%} (নির্ধারিত সীমা {match_limit:.0%}-এর নিচে)। এই মডেলটি শুধু আলু ও টমেটো পাতা পরীক্ষা করে।"
                if lang == "bn"
                else f"Leaf similarity to Potato/Tomato is {leaf_match_score:.1%} (below the {match_limit:.0%} limit). This model only checks Potato and Tomato leaves."
            )
            st.markdown(
                f"""
                <div class="leaf-card leaf-unsure">
                    <span class="leaf-pill pill-unsure">{t['other_pill']}</span>
                    <div style="font-size:1.15rem; font-weight:700; color:#fef3c7;">{t['other_title']}</div>
                    <div style="font-size:0.82rem; margin-top:0.2rem; color:#fde68a;">{other_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif is_unsure:
            unsure_desc = (
                f"নিশ্চয়তার হার নির্ধারিত {threshold:.0%} সীমার নিচে। পরিষ্কার আলোতে একরঙা পটভূমিতে আবার ছবি তুলুন।"
                if lang == "bn"
                else f"Confidence is below your {threshold:.0%} limit. Try a clearer photo of one leaf on a plain surface."
            )
            st.markdown(
                f"""
                <div class="leaf-card leaf-unsure">
                    <span class="leaf-pill pill-unsure">{t['unsure_pill']} ({top_conf:.1%})</span>
                    <div style="font-size:1.12rem; font-weight:700; color:#fef3c7;">{t['unsure_prefix']} {meta['display']}</div>
                    <div style="font-size:0.82rem; margin-top:0.2rem; color:#fde68a;">{unsure_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif meta["status"] == "Healthy":
            st.markdown(
                f"""
                <div class="leaf-card leaf-healthy">
                    <span class="leaf-pill pill-healthy">🌿 {meta['badge']}</span>
                    <div style="font-size:1.18rem; font-weight:700; color:#ecfdf5;">{meta['display']}</div>
                    <div style="font-size:0.82rem; margin-top:0.2rem; color:#a7f3d0;">{meta['summary']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="leaf-card leaf-diseased">
                    <span class="leaf-pill pill-diseased">{meta['badge']}</span>
                    <div style="font-size:1.18rem; font-weight:700; color:#fef2f2;">{meta['display']}</div>
                    <div style="font-size:0.82rem; margin-top:0.2rem; color:#fecaca;">{meta['summary']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        match_display = f"{leaf_match_score:.1%}" if leaf_match_score is not None else "N/A"
        plant_display = t["other_plant_val"] if is_other_plant else meta["plant"]
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-box"><div class="kpi-lbl">{t['kpi_match']}</div><div class="kpi-num">{match_display}</div></div>
                <div class="kpi-box"><div class="kpi-lbl">{t['kpi_conf']}</div><div class="kpi-num">{top_conf:.1%}</div></div>
                <div class="kpi-box"><div class="kpi-lbl">{t['kpi_plant']}</div><div class="kpi-num">{plant_display}</div></div>
                <div class="kpi-box"><div class="kpi-lbl">{t['kpi_speed']}</div><div class="kpi-num">{prep_ms + model_ms:.0f} ms</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        actions_list = t["other_actions"] if is_other_plant else meta["actions"]
        steps_li = "".join(f"<li>{tip}</li>" for tip in actions_list)
        st.markdown(
            f"""
            <div class="moss-panel">
                <div class="moss-heading" style="margin-bottom:0.4rem;">{t['todo_head']}</div>
                <ol class="botanical-list">{steps_li}</ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_metrics:
        st.markdown(f'<div class="moss-heading">{t["col3_head"]}</div>', unsafe_allow_html=True)

        tab_scores, tab_eval, tab_export = st.tabs(
            [t["tab_scores"], t["tab_eval"], t["tab_export"]]
        )

        with tab_scores:
            bars_html = ""
            for idx in ranked:
                c_key = CLASS_NAMES[idx]
                c_disp = meta_dict[c_key]["display"]
                prob_val = float(probs[idx])
                raw_val = float(raw_scores[idx])
                pct_w = min(max(prob_val * 100.0, 0.0), 100.0)
                if is_other_plant:
                    color = "#6b7280"
                elif idx == top_idx:
                    color = "#34d399" if "healthy" in c_key else "#f87171"
                else:
                    color = "#4b5563"
                raw_str = f" ({raw_val:+.2f})" if show_raw_scores else ""
                bars_html += (
                    f'<div class="score-row">'
                    f'<div class="score-top"><span><strong>{c_disp}</strong></span>'
                    f'<span style="font-family:monospace;"><strong>{prob_val:.2%}</strong>{raw_str}</span></div>'
                    f'<div class="bar-bg"><div class="bar-fill" style="width:{pct_w:.2f}%; background:{color};"></div></div>'
                    f'</div>'
                )
            st.markdown(f'<div class="moss-panel">{bars_html}</div>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div class="moss-panel" style="margin-top:0.6rem;">
                    <div class="moss-heading">{t['perf_head']}</div>
                    <div class="kpi-grid" style="margin-bottom:0;">
                        <div class="kpi-box"><div class="kpi-lbl">{t['acc']}</div><div class="kpi-num">{ov['accuracy']:.1f}%</div></div>
                        <div class="kpi-box"><div class="kpi-lbl">{t['prec']}</div><div class="kpi-num">{ov['precision']:.1f}%</div></div>
                        <div class="kpi-box"><div class="kpi-lbl">{t['rec']}</div><div class="kpi-num">{ov['recall']:.1f}%</div></div>
                        <div class="kpi-box"><div class="kpi-lbl">{t['f1']}</div><div class="kpi-num">{ov['f1_score']:.1f}%</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with tab_eval:
            st.markdown(
                f"""
                <div class="moss-panel">
                    <div class="moss-heading">{t['perf_head']}</div>
                    <div class="kpi-grid">
                        <div class="kpi-box"><div class="kpi-lbl">{t['acc']}</div><div class="kpi-num">{ov['accuracy']:.2f}%</div></div>
                        <div class="kpi-box"><div class="kpi-lbl">{t['prec']}</div><div class="kpi-num">{ov['precision']:.2f}%</div></div>
                        <div class="kpi-box"><div class="kpi-lbl">{t['rec']}</div><div class="kpi-num">{ov['recall']:.2f}%</div></div>
                        <div class="kpi-box"><div class="kpi-lbl">{t['f1']}</div><div class="kpi-num">{ov['f1_score']:.2f}%</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            per_cls = eval_metrics.get("per_class", {})
            rows = []
            for c_key in CLASS_NAMES:
                m = per_cls.get(c_key, {"precision": 0.0, "recall": 0.0, "f1": 0.0})
                rows.append(
                    {
                        "Class": meta_dict[c_key]["display"],
                        "Precision": f"{m['precision']:.2f}%",
                        "Recall": f"{m['recall']:.2f}%",
                        "F1 Score": f"{m['f1']:.2f}%",
                    }
                )
            st.dataframe(rows, use_container_width=True, hide_index=True)

        with tab_export:
            report_data = {
                "time_utc": datetime.utcnow().isoformat() + "Z",
                "language": lang,
                "photo_source": source_name,
                "result": {
                    "is_potato_or_tomato": not is_other_plant,
                    "leaf_similarity_pct": round(leaf_match_score * 100, 2)
                    if leaf_match_score is not None
                    else None,
                    "label": t["other_title"] if is_other_plant else meta["display"],
                    "status": "Unsupported Plant" if is_other_plant else meta["status"],
                    "confidence_pct": round(top_conf * 100, 2),
                },
                "all_scores_pct": {
                    meta_dict[CLASS_NAMES[i]]["display"]: round(float(probs[i]) * 100, 2)
                    for i in ranked
                },
                "model_test_metrics": eval_metrics["overall"],
                "cutout_details": seg_details,
                "speed_ms": {"cutout": prep_ms, "model": model_ms},
            }
            st.json(report_data, expanded=False)
            st.download_button(
                label=t["dl_btn"],
                data=json.dumps(report_data, indent=2, ensure_ascii=False),
                file_name=f"phytoscan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True,
            )