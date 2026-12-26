import io
import re
from difflib import SequenceMatcher

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="Open eKYC Service", version="0.6.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MIN_WIDTH = 400
MIN_HEIGHT = 250
BLUR_THRESHOLD = 10.0
MIN_BRIGHTNESS = 50.0
MAX_BRIGHTNESS = 215.0

FACE_REJECT_THRESHOLD = 40.0
FACE_MATCH_THRESHOLD = 65.0

NAME_REJECT_THRESHOLD = 50.0
NAME_MATCH_THRESHOLD = 80.0

VALID_MOVES = {"turn_left", "turn_right", "look_up", "look_down"}


def load_rgb_image(content: bytes):
    if not content:
        return None
    try:
        return Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, Exception):
        return None


def analyze_image_quality(pil_img: Image.Image) -> dict:
    width, height = pil_img.size
    low_resolution = width < MIN_WIDTH or height < MIN_HEIGHT

    np_img = np.array(pil_img)
    gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blurry = blur_score < BLUR_THRESHOLD

    brightness = float(np.mean(gray))
    if brightness < MIN_BRIGHTNESS:
        lighting_issue = "too_dark"
    elif brightness > MAX_BRIGHTNESS:
        lighting_issue = "overexposed"
    else:
        lighting_issue = "none"

    return {
        "valid_image": True,
        "width": width,
        "height": height,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "is_blurry": is_blurry,
        "low_resolution": low_resolution,
        "lighting_issue": lighting_issue,
    }


def normalized_vector(pil_img: Image.Image, size: tuple[int, int] = (160, 160)) -> np.ndarray:
    gray_resized = pil_img.convert("L").resize(size)
    arr = np.array(gray_resized, dtype="float32")
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std > 1e-6:
        norm_arr = (arr - mean) / std
    else:
        norm_arr = arr - mean
    return norm_arr.flatten()


def compare_two_images(img1: Image.Image, img2: Image.Image) -> dict:
    v1 = normalized_vector(img1)
    v2 = normalized_vector(img2)

    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 == 0.0 or norm2 == 0.0:
        cosine_sim = 0.0
    else:
        cosine_sim = float(np.dot(v1, v2) / (norm1 * norm2))

    similarity = max(0.0, min(100.0, round(((cosine_sim + 1.0) / 2.0) * 100.0, 2)))

    if similarity >= FACE_MATCH_THRESHOLD:
        match_level = "high"
        matched = True
    elif similarity >= FACE_REJECT_THRESHOLD:
        match_level = "medium"
        matched = False
    else:
        match_level = "low"
        matched = False

    return {
        "similarity_score": similarity,
        "matched": matched,
        "match_level": match_level,
        "reject_threshold": FACE_REJECT_THRESHOLD,
        "match_threshold": FACE_MATCH_THRESHOLD,
        "mode": "normalized_cosine_comparison",
    }


def normalize_name(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compare_names(submitted_name: str, reference_name: str) -> dict:
    norm_sub = normalize_name(submitted_name)
    norm_ref = normalize_name(reference_name)

    if not norm_sub or not norm_ref:
        return {
            "submitted_name": submitted_name,
            "reference_name": reference_name,
            "normalized_submitted": norm_sub,
            "normalized_reference": norm_ref,
            "similarity_score": 0.0,
            "matched": False,
            "match_level": "missing",
        }

    seq_ratio = SequenceMatcher(None, norm_sub, norm_ref).ratio() * 100.0

    tokens_sub = set(norm_sub.split())
    tokens_ref = set(norm_ref.split())
    token_overlap = (
        (len(tokens_sub & tokens_ref) / max(len(tokens_sub), len(tokens_ref))) * 100.0
        if tokens_sub and tokens_ref
        else 0.0
    )

    score = round((seq_ratio * 0.6) + (token_overlap * 0.4), 2)

    if score >= NAME_MATCH_THRESHOLD:
        match_level = "high"
        matched = True
    elif score >= NAME_REJECT_THRESHOLD:
        match_level = "medium"
        matched = False
    else:
        match_level = "low"
        matched = False

    return {
        "submitted_name": submitted_name,
        "reference_name": reference_name,
        "normalized_submitted": norm_sub,
        "normalized_reference": norm_ref,
        "similarity_score": score,
        "matched": matched,
        "match_level": match_level,
        "reject_threshold": NAME_REJECT_THRESHOLD,
        "match_threshold": NAME_MATCH_THRESHOLD,
    }


def parse_moves(raw_moves: str | None) -> list[str]:
    if not raw_moves:
        return []
    return [item.strip().lower() for item in raw_moves.split(",") if item.strip()]


async def evaluate_liveness(
    expected_challenges_raw: str | None,
    completed_challenges_raw: str | None,
    liveness_frames: list[UploadFile] | None,
) -> tuple[dict | None, list[str]]:
    expected = parse_moves(expected_challenges_raw)
    completed = parse_moves(completed_challenges_raw)
    frames = [f for f in (liveness_frames or []) if f and f.filename]

    if not expected and not completed and not frames:
        return None, []

    reasons: list[str] = []
    invalid_expected = [m for m in expected if m not in VALID_MOVES]
    invalid_completed = [m for m in completed if m not in VALID_MOVES]

    if invalid_expected:
        reasons.append(f"invalid_expected_challenges ({','.join(invalid_expected)})")
    if invalid_completed:
        reasons.append(f"invalid_completed_challenges ({','.join(invalid_completed)})")

    missing_moves = [m for m in expected if m not in completed]
    order_matched = (expected == completed) if expected and completed else False

    if expected and missing_moves:
        reasons.append(f"missing_liveness_moves ({','.join(missing_moves)})")
    elif expected and completed and not order_matched:
        reasons.append("liveness_moves_order_mismatch")

    valid_frames_count = 0
    frame_issues: list[str] = []

    for idx, frame in enumerate(frames, start=1):
        content = await frame.read()
        img = load_rgb_image(content)
        if img is None:
            frame_issues.append(f"frame_{idx}_invalid")
            continue

        q = analyze_image_quality(img)
        if q["is_blurry"] or q["lighting_issue"] != "none":
            frame_issues.append(
                f"frame_{idx}_quality_issue (blur={q['blur_score']}, lighting={q['lighting_issue']})"
            )
        else:
            valid_frames_count += 1

    if frame_issues:
        reasons.extend(frame_issues)

    liveness_passed = (
        len(reasons) == 0
        and len(expected) > 0
        and len(missing_moves) == 0
        and order_matched
        and (len(frames) == 0 or valid_frames_count == len(frames))
    )

    result = {
        "passed": liveness_passed,
        "expected_challenges": expected,
        "completed_challenges": completed,
        "missing_challenges": missing_moves,
        "order_matched": order_matched,
        "frames_received": len(frames),
        "valid_frames_count": valid_frames_count,
        "allowed_moves": sorted(VALID_MOVES),
    }
    return result, reasons


def collect_quality_reasons(prefix: str, quality: dict) -> list[str]:
    reasons = []
    if quality["low_resolution"]:
        reasons.append(f"{prefix}_low_resolution ({quality['width']}x{quality['height']})")
    if quality["is_blurry"]:
        reasons.append(f"{prefix}_blurry (score={quality['blur_score']})")
    if quality["lighting_issue"] != "none":
        reasons.append(
            f"{prefix}_lighting_issue ({quality['lighting_issue']}, brightness={quality['brightness']})"
        )
    return reasons


@app.get("/")
def health_check():
    return {"status": "ok", "message": "eKYC service is running"}


@app.post("/api/v1/verify")
async def verify_images(
    document_image: UploadFile = File(...),
    selfie_image: UploadFile | None = File(default=None),
    submitted_name: str | None = Form(default=None),
    expected_challenges: str | None = Form(default=None),
    completed_challenges: str | None = Form(default=None),
    liveness_frames: list[UploadFile] | None = File(default=None),
):
    doc_bytes = await document_image.read()
    doc_img = load_rgb_image(doc_bytes)

    if doc_img is None:
        return {
            "status": "rejected",
            "reasons": ["invalid_or_empty_document_image"],
            "document_quality": None,
            "selfie_quality": None,
            "face_match": None,
            "name_match": None,
            "liveness": None,
        }

    doc_quality = analyze_image_quality(doc_img)
    reasons = collect_quality_reasons("document", doc_quality)

    selfie_quality = None
    face_match = None
    name_match = None

    if selfie_image is not None and selfie_image.filename:
        selfie_bytes = await selfie_image.read()
        selfie_img = load_rgb_image(selfie_bytes)
        if selfie_img is None:
            reasons.append("invalid_or_empty_selfie_image")
        else:
            selfie_quality = analyze_image_quality(selfie_img)
            reasons.extend(collect_quality_reasons("selfie", selfie_quality))
            face_match = compare_two_images(doc_img, selfie_img)
            if face_match["match_level"] == "low":
                reasons.append(f"face_mismatch (score={face_match['similarity_score']})")
            elif face_match["match_level"] == "medium":
                reasons.append(f"face_medium_similarity (score={face_match['similarity_score']})")

    if submitted_name:
        name_match = {
            "submitted_name": submitted_name,
            "normalized_submitted": normalize_name(submitted_name),
            "status": "received_without_reference_document_text",
        }

    liveness_result, liveness_reasons = await evaluate_liveness(
        expected_challenges,
        completed_challenges,
        liveness_frames,
    )
    if liveness_reasons:
        reasons.extend(liveness_reasons)

    has_hard_rejection = (
        (face_match is not None and face_match["match_level"] == "low")
        or (
            liveness_result is not None
            and not liveness_result["passed"]
            and bool(liveness_result["missing_challenges"])
        )
    )

    if not reasons:
        status = "verified"
        reasons.append("verification_passed")
    elif has_hard_rejection:
        status = "rejected"
    else:
        status = "uncertain"

    return {
        "status": status,
        "document_file": document_image.filename,
        "selfie_file": selfie_image.filename if selfie_image else None,
        "document_quality": doc_quality,
        "selfie_quality": selfie_quality,
        "face_match": face_match,
        "name_match": name_match,
        "liveness": liveness_result,
        "reasons": reasons,
    }