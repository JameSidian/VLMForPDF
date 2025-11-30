#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Drawing Extraction Pipeline v2

Based on original extract_drawings.py but with:
- Multi-model support (Claude 3.5 Sonnet, GPT-4o, Gemini)
- Spatial relationship detection between text and linework
- Better vision model prompts
- Retry logic with tenacity
"""

import os, re, json, base64, argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

import numpy as np
import cv2

# PDF -> images (for OCR/Vision path)
from pdf2image import convert_from_path

# OCR
import pytesseract
from PIL import Image

# Optional: PaddleOCR
try:
    from paddleocr import PaddleOCR  # type: ignore
except Exception:
    PaddleOCR = None

# LLM clients
from openai import OpenAI
try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# Retry logic
from tenacity import retry, stop_after_attempt, wait_exponential

# Import spatial relationship detector
from spatial_relationships import SpatialRelationshipDetector, SpatialRelationship


# =============================
# Data structures
# =============================
@dataclass
class PageBundle:
    page_no: int
    sheet_hint: Optional[str]
    ocr_text: str
    leaders: List[str]
    dimensions: List[str]
    tables: List[str]
    element_tag: Optional[str] = None
    image_path: Optional[str] = None
    vector_elements: Optional[Dict] = None
    text_blocks: Optional[List[Dict]] = None
    spatial_relationships: Optional[str] = None


# =============================
# Regex helpers
# =============================
DIMENSION_RE = re.compile(r"(\d+'-\d+\"|\d+\"|\d+\s*mm|\d+\s*cm|\d+\s*m)\b", re.I)
LEADER_TOKENS = [
    "T/O WALL", "T/O FTG", "SEE CIVIL", "SEE PLAN", "FIN. GRADE",
    "NORTH SIDE GRADE", "SEE STRUCT", "SEE ARCH"
]


# =============================
# PDF library detection
# =============================
def _try_pdf_libs():
    libs = {"fitz": None, "pdfminer": None}
    try:
        import fitz  # type: ignore (PyMuPDF)
        libs["fitz"] = fitz
    except:
        pass
    
    try:
        from pdfminer.high_level import extract_pages  # type: ignore
        from pdfminer.layout import (
            LTTextContainer, LTChar, LTLine, LTRect, LTCurve
        )
        libs["pdfminer"] = {
            "extract_pages": extract_pages,
            "LTTextContainer": LTTextContainer,
            "LTChar": LTChar,
            "LTLine": LTLine,
            "LTRect": LTRect,
            "LTCurve": LTCurve
        }
    except:
        pass
    
    return libs


# =============================
# Helper functions
# =============================
def detect_dimensions(text: str) -> List[str]:
    return DIMENSION_RE.findall(text)


def detect_leaders(text: str) -> List[str]:
    found = []
    for tok in LEADER_TOKENS:
        if tok.lower() in text.lower():
            found.append(tok)
    return found


def ensure_dirs(cfg: Dict[str, Any]):
    Path(cfg.get("work_dir", "work")).mkdir(parents=True, exist_ok=True)


def maybe_disable_pil_bomb_check(cfg: Dict[str, Any]):
    if cfg.get("disable_pil_bomb_check", False):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None


def pdf_to_images(pdf_path: str, work_dir: str, dpi: int = 300) -> List[str]:
    images = convert_from_path(pdf_path, dpi=dpi)
    out_paths = []
    for i, img in enumerate(images, start=1):
        out = Path(work_dir) / f"page_{i}.png"
        img.save(out, "PNG")
        out_paths.append(str(out))
    return out_paths


def upscale_image_if_needed(in_path: str, out_path: str, scale: float):
    img = Image.open(in_path)
    if scale <= 1.01:
        img.save(out_path)
        return
    w, h = img.size
    img = img.resize((int(w*scale), int(h*scale)), resample=Image.LANCZOS)
    img.save(out_path)


# =============================
# PDF Quality Assessment
# =============================
def assess_pdf_text_quality(pdf_path: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Automatically assess if PDF is suitable for text extraction."""
    
    libs = _try_pdf_libs()
    if not libs["fitz"]:
        return {
            "use_text_path": False, 
            "reason": "PyMuPDF not available",
            "text_coverage": 0.0,
            "font_quality": 0.0,
            "has_text_layer": False
        }
    
    try:
        doc = libs["fitz"].open(pdf_path)
    except Exception as e:
        return {
            "use_text_path": False,
            "reason": f"PDF open failed: {e}",
            "text_coverage": 0.0,
            "font_quality": 0.0,
            "has_text_layer": False
        }
    
    # Get thresholds from config
    thresholds = cfg.get("text_quality_thresholds", {})
    min_text_coverage = thresholds.get("min_text_coverage", 0.3)
    min_font_quality = thresholds.get("min_font_quality", 0.7)
    
    metrics = {
        "total_pages": doc.page_count,
        "text_coverage": 0.0,
        "searchable_text_ratio": 0.0,
        "font_quality": 0.0,
        "has_text_layer": False,
        "use_text_path": False,
        "reason": ""
    }
    
    total_text_blocks = 0
    total_searchable_chars = 0
    total_chars = 0
    
    for page_num in range(min(doc.page_count, 5)):  # Sample first 5 pages
        page = doc.load_page(page_num)
        
        # Check text layer presence and quality
        text_blocks = page.get_text_blocks()
        
        if text_blocks:
            metrics["has_text_layer"] = True
            total_text_blocks += len(text_blocks)
            
            # Calculate text coverage (text area vs page area)
            text_area = 0
            for block in text_blocks:
                if len(block) >= 4:  # Has bbox coordinates
                    x0, y0, x1, y1 = block[:4]
                    text_area += (x1 - x0) * (y1 - y0)
            
            page_area = page.rect.width * page.rect.height
            if page_area > 0:
                metrics["text_coverage"] += text_area / page_area
            
            # Check text searchability
            full_text = page.get_text()
            total_chars += len(full_text)
            searchable_chars = len([c for c in full_text if c.isalnum() or c.isspace()])
            total_searchable_chars += searchable_chars
            
            # Check font embedding quality
            try:
                fonts = page.get_fonts()
                if fonts:
                    embedded_fonts = sum(1 for f in fonts if len(f) > 3 and f[3])  # Has font file
                    metrics["font_quality"] += embedded_fonts / len(fonts)
            except:
                pass  # Font info not available
    
    # Average metrics across sampled pages
    sampled_pages = min(doc.page_count, 5)
    doc.close()
    
    if sampled_pages > 0:
        metrics["text_coverage"] /= sampled_pages
        metrics["font_quality"] /= sampled_pages
    
    if total_chars > 0:
        metrics["searchable_text_ratio"] = total_searchable_chars / total_chars
    
    # Decision logic
    if not metrics["has_text_layer"]:
        metrics["reason"] = "No searchable text layer found"
    elif metrics["text_coverage"] < min_text_coverage:
        metrics["reason"] = f"Text coverage too low: {metrics['text_coverage']:.1%} < {min_text_coverage:.1%}"
    elif metrics["font_quality"] < min_font_quality:
        metrics["reason"] = f"Font quality too low: {metrics['font_quality']:.1%} < {min_font_quality:.1%}"
    elif total_text_blocks < 5:
        metrics["reason"] = f"Too few text blocks: {total_text_blocks}"
    else:
        metrics["use_text_path"] = True
        metrics["reason"] = "Good text quality detected"
    
    return metrics


# =============================
# Text + Vector extraction (for high-quality PDFs)
# =============================
def extract_text_and_vectors_fitz(pdf_path: str, page_idx: int) -> PageBundle:
    """Extract text and vector elements using PyMuPDF."""
    import fitz
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_idx - 1)
    
    # Extract text with bounding boxes
    text_blocks = []
    blocks = page.get_text("dict")["blocks"]
    full_text = []
    
    for block in blocks:
        if block.get("type") == 0:  # Text block
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    bbox = span.get("bbox", [0, 0, 0, 0])
                    full_text.append(text)
                    text_blocks.append({
                        "text": text,
                        "bbox": bbox,
                        "font": span.get("font", ""),
                        "size": span.get("size", 0)
                    })
    
    ocr_text = " ".join(full_text)
    
    # Extract simple vector primitives
    vector_elements = {"lines": [], "curves": [], "rectangles": []}
    
    try:
        paths = page.get_drawings()
        for path in paths:
            if path.get("type") == "l":  # Line
                vector_elements["lines"].append(path)
            elif path.get("type") == "c":  # Curve
                vector_elements["curves"].append(path)
            elif path.get("type") == "re":  # Rectangle
                vector_elements["rectangles"].append(path)
    except:
        pass
    
    doc.close()
    
    return PageBundle(
        page_no=page_idx,
        sheet_hint=None,
        ocr_text=ocr_text,
        leaders=detect_leaders(ocr_text),
        dimensions=detect_dimensions(ocr_text),
        tables=[],
        vector_elements=vector_elements,
        text_blocks=text_blocks
    )


# =============================
# Spatial Relationship Detection
# =============================
def detect_spatial_relationships(page_bundle: PageBundle, cfg: Dict[str, Any]) -> str:
    """Detect spatial relationships between text and linework."""
    if not page_bundle.text_blocks or not page_bundle.vector_elements:
        return ""
    
    try:
        detector = SpatialRelationshipDetector(
            distance_threshold=cfg.get("spatial_distance_threshold", 50.0),
            dimension_distance_threshold=cfg.get("spatial_dimension_distance", 30.0)
        )
        
        relationships = detector.detect_relationships(
            page_bundle.text_blocks,
            page_bundle.vector_elements
        )
        
        if not relationships:
            return ""
        
        # Format relationships for LLM
        rel_text = []
        for rel in relationships[:20]:  # Limit to top 20
            rel_text.append(
                f"- Text '{rel.text_content[:50]}' at {rel.text_bbox[:2]} "
                f"is {rel.relationship_type} to {rel.geometry_type} "
                f"at {rel.geometry_bbox[:2]} (distance: {rel.distance:.1f}px)"
            )
        
        return "\n".join(rel_text)
    except Exception as e:
        print(f"Warning: Spatial relationship detection failed: {e}")
        return ""


# =============================
# OCR helpers
# =============================
def ocr_image_tesseract(img_path: str, lang: str = 'eng', psm: int = 6) -> str:
    img = Image.open(img_path)
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")


def ocr_image_paddle(img_path: str) -> str:
    if PaddleOCR is None:
        raise RuntimeError("PaddleOCR not installed")
    ocr = PaddleOCR(use_angle_cls=True, lang='en')
    result = ocr.ocr(img_path, cls=True)
    lines = []
    if result and result[0]:
        for line in result[0]:
            if len(line) >= 2:
                lines.append(line[1][0])
    return "\n".join(lines)


# =============================
# Whitespace segmentation
# =============================
def _binarize_for_whitespace(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    adap = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 10)
    bin_img = adap
    if np.mean(bin_img) < 127:
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if np.mean(bin_img) < 127:
        bin_img = 255 - bin_img
    return bin_img


def _ignore_bands(mask: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    h, w = mask.shape[:2]
    rb = int(w * float(cfg.get("ws_ignore_right_band_frac", 0.0)))
    tb = int(h * float(cfg.get("ws_ignore_top_band_frac", 0.0)))
    bb = int(h * float(cfg.get("ws_ignore_bottom_band_frac", 0.0)))
    if rb > 0: mask[:, w-rb:w] = 255
    if tb > 0: mask[0:tb, :] = 255
    if bb > 0: mask[h-bb:h, :] = 255
    return mask


def _merge_overlaps(boxes: List[tuple], iou_threshold: float = 0.22) -> List[tuple]:
    def iou(a, b):
        ax1, ay1, aw, ah = a; ax2, ay2 = ax1+aw, ay1+ah
        bx1, by1, bw, bh = b; bx2, by2 = bx1+bw, by1+bh
        interx1, intery1 = max(ax1, bx1), max(ay1, by1)
        interx2, intery2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, interx2 - interx1), max(0, intery2 - intery1)
        inter = iw * ih
        union = aw*ah + bw*bh - inter
        return inter / union if union else 0.0
    kept = []
    for b in sorted(boxes, key=lambda r: r[2]*r[3], reverse=True):
        if all(iou(b, k) < iou_threshold for k in kept):
            kept.append(b)
    return kept


def _grow_to_whitespace(bin_img: np.ndarray, rect: tuple, min_ws: int, max_iter: int = 40) -> tuple:
    h, w = bin_img.shape[:2]
    x, y, ww, hh = rect
    x = max(0, x); y = max(0, y); ww = min(ww, w-x); hh = min(hh, h-y)

    def white_ok(x, y, ww, hh):
        if x - min_ws >= 0 and np.mean(bin_img[y:y+hh, x-min_ws:x]) < 240: return False
        if x+ww+min_ws <= w and np.mean(bin_img[y:y+hh, x+ww:x+ww+min_ws]) < 240: return False
        if y - min_ws >= 0 and np.mean(bin_img[y-min_ws:y, x:x+ww]) < 240: return False
        if y+hh+min_ws <= h and np.mean(bin_img[y+hh:y+hh+min_ws, x:x+ww]) < 240: return False
        return True

    for _ in range(max_iter):
        step = max(3, min_ws // 3)
        nx = max(0, x - step)
        ny = max(0, y - step)
        nww = min(w - nx, ww + 2*step)
        nhh = min(h - ny, hh + 2*step)
        if white_ok(nx, ny, nww, nhh):
            x, y, ww, hh = nx, ny, nww, nhh
        else:
            break
    return (x, y, ww, hh)


def crop_elements_by_whitespace(img_path: str, out_dir: str, cfg: Dict[str, Any]) -> List[str]:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    bin_img = _binarize_for_whitespace(img)
    bin_img = _ignore_bands(bin_img, cfg)

    ink = (bin_img < 250).astype(np.uint8) * 255

    k1 = int(cfg.get("ws_morph_kernel_px", 11))
    it1 = int(cfg.get("ws_morph_iter", 1))
    kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (k1, k1))
    glued = cv2.dilate(ink, kernel1, iterations=it1)

    k2 = int(cfg.get("ws_annotation_kernel_px", 21))
    it2 = int(cfg.get("ws_annotation_iter", 1))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (k2, k2))
    glued = cv2.dilate(glued, kernel2, iterations=it2)

    contours, _ = cv2.findContours(glued, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = int(cfg.get("ws_min_area_px", 180000))
    boxes = []
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        if area < min_area:
            continue
        if ww > 0.96*w and hh > 0.96*h:
            continue
        boxes.append((x, y, ww, hh))

    if not boxes:
        return []

    boxes = _merge_overlaps(boxes, iou_threshold=float(cfg.get("ws_iou_merge", 0.22)))

    min_ws = int(cfg.get("ws_min_whitespace_px", 60))
    pad = int(cfg.get("ws_pad_px", 80))
    grown = []
    for (x, y, ww, hh) in boxes:
        gx, gy, gww, ghh = _grow_to_whitespace(bin_img, (x, y, ww, hh), min_ws)
        gx = max(0, gx - pad); gy = max(0, gy - pad)
        gww = min(w - gx, gww + 2*pad); ghh = min(h - gy, ghh + 2*pad)
        grown.append((gx, gy, gww, ghh))

    grown = sorted(grown, key=lambda b: (b[1]//200, b[0]))
    limit = int(cfg.get("ws_max_elements_per_page", 20))
    if len(grown) > limit:
        grown = grown[:limit]

    crops = []
    for i, (x, y, ww, hh) in enumerate(grown, start=1):
        crop = img[y:y+hh, x:x+ww]
        out = Path(out_dir) / f"{Path(img_path).stem}_ws{i:02d}.png"
        cv2.imwrite(str(out), crop)
        crops.append(str(out))

    if cfg.get("ws_debug_overlays", False):
        overlay = img.copy()
        for (x, y, ww, hh) in grown:
            cv2.rectangle(overlay, (x, y), (x+ww, y+hh), (40, 200, 40), 6)
        cv2.imwrite(str(Path(out_dir) / f"{Path(img_path).stem}_ws_overlay.png"), overlay)

    return crops


# =============================
# LLM Client Setup
# =============================
def get_llm_clients(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Initialize all available LLM clients."""
    clients = {}
    
    # OpenAI
    api_key = cfg.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    if api_key:
        clients["openai"] = OpenAI(api_key=api_key)
    
    # Anthropic
    if anthropic:
        api_key = cfg.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY")
        if api_key:
            clients["anthropic"] = anthropic.Anthropic(api_key=api_key)
    
    # Google Gemini
    if genai:
        api_key = cfg.get("google_api_key") or os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            clients["google"] = genai
    
    return clients


# =============================
# LLM Call with Retry
# =============================
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def call_llm_with_retry(provider: str, client, schema: Dict[str, Any], 
                       pages: List[PageBundle], cfg: Dict[str, Any],
                       model: str) -> Dict[str, Any]:
    """Call LLM with retry logic."""
    if provider == "openai":
        return call_llm_openai(client, schema, pages, model, cfg)
    elif provider == "anthropic":
        return call_llm_claude(client, schema, pages, model, cfg)
    elif provider == "google":
        return call_llm_gemini(client, schema, pages, model, cfg)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def call_llm_openai(client: OpenAI, schema: Dict[str, Any], 
                   pages: List[PageBundle], model: str,
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call OpenAI with structured output."""
    payload = {"pages": [asdict(p) for p in pages]}
    
    instructions = build_instructions(pages, cfg)
    
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(payload)}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "sheet_package",
                "schema": schema,
                "strict": False
            }
        }
    )
    out_text = resp.choices[0].message.content
    return json.loads(out_text)


def call_llm_claude(client, schema: Dict[str, Any], 
                   pages: List[PageBundle], model: str,
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call Claude with JSON response."""
    payload = {"pages": [asdict(p) for p in pages]}
    
    instructions = build_instructions(pages, cfg)
    instructions += f"\n\nReturn JSON matching this schema:\n{json.dumps(schema, indent=2)}"
    
    message = client.messages.create(
        model=model,
        max_tokens=16000,
        messages=[{
            "role": "user",
            "content": f"{instructions}\n\nData to extract:\n{json.dumps(payload)}"
        }]
    )
    
    out_text = message.content[0].text
    return json.loads(out_text)


def call_llm_gemini(client, schema: Dict[str, Any], 
                   pages: List[PageBundle], model: str,
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call Gemini with JSON response."""
    payload = {"pages": [asdict(p) for p in pages]}
    
    instructions = build_instructions(pages, cfg)
    instructions += f"\n\nReturn JSON matching this schema:\n{json.dumps(schema, indent=2)}"
    
    model_obj = client.GenerativeModel(model)
    response = model_obj.generate_content(
        f"{instructions}\n\nData to extract:\n{json.dumps(payload)}"
    )
    
    return json.loads(response.text)


def build_instructions(pages: List[PageBundle], cfg: Dict[str, Any]) -> str:
    """Build enhanced instructions with spatial context."""
    instructions = [
        "You are a structural-drawing interpreter. Output only JSON that matches the provided schema.",
        "",
        "Extract: title block, general notes, plans, sections/details, dimensions, rebar callouts, ",
        "and design tables. Use numeric units as shown. Unknown/illegible -> null.",
        "",
        "CRITICAL: Pay close attention to OVERALL DIMENSIONS for plans and elevations.",
        "- Look for the largest dimension strings that span the entire drawing",
        "- These are typically at the top and sides of plans",
        "- Don't confuse interior dimensions with overall dimensions",
        ""
    ]
    
    # Add spatial relationship context if available
    if pages and pages[0].spatial_relationships:
        instructions.append("=== SPATIAL RELATIONSHIPS (Text to Linework) ===")
        instructions.append(pages[0].spatial_relationships)
        instructions.append("")
        instructions.append("Use these relationships to:")
        instructions.append("- Link dimension text to the elements they measure")
        instructions.append("- Link labels to the shapes they name")
        instructions.append("- Link annotations to referenced details")
        instructions.append("")
    
    instructions.append("Return JSON only—no prose, no markdown.")
    
    return "\n".join(instructions)


# =============================
# Vision LLM calls
# =============================
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def call_llm_vision(schema: Dict[str, Any], image_paths: List[str], 
                   provider: str, model: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call vision LLM with images."""
    clients = get_llm_clients(cfg)
    
    instructions = (
        "You are a structural-drawing interpreter. Output only JSON that matches the provided schema.\n\n"
        "From images, extract title block, general notes, plans, sections/details, scales/dimensions, "
        "rebar sizes/spacings, covers, footing/stem dims, and drainage notes. Unknown -> null.\n\n"
        "CRITICAL: Pay close attention to OVERALL DIMENSIONS:\n"
        "- Look for the largest dimension strings at the top and sides of plans\n"
        "- These span the entire drawing and represent total length/width\n"
        "- Don't confuse interior room dimensions with overall building dimensions\n"
        "- Carefully trace dimension lines to see what they actually measure\n\n"
        "Use spatial reasoning to connect text with linework:\n"
        "- Which dimension string is closest to which dimension line?\n"
        "- Which note is pointing to which element?\n"
        "- Which label describes which shape?\n\n"
        "Return JSON only—no prose."
    )
    
    if provider == "openai":
        client = clients["openai"]
        user_content: List[Dict[str, Any]] = [
            {"type": "text", "text": instructions}
        ]
        for p in image_paths:
            with open(p, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            })
        
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You output JSON only."},
                {"role": "user", "content": user_content}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "sheet_package",
                    "schema": schema,
                    "strict": False
                }
            }
        )
        out_text = resp.choices[0].message.content
        return json.loads(out_text)
        
    elif provider == "anthropic":
        client = clients["anthropic"]
        image_content = []
        for p in image_paths:
            with open(p, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = Path(p).suffix.lower()
            media_type = "image/png" if ext == ".png" else "image/jpeg"
            image_content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64
                }
            })
        
        message = client.messages.create(
            model=model,
            max_tokens=16000,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": instructions},
                    *image_content,
                    {"type": "text", "text": f"Return JSON matching this schema:\n{json.dumps(schema, indent=2)}"}
                ]
            }]
        )
        out_text = message.content[0].text
        return json.loads(out_text)
    
    else:
        raise ValueError(f"Vision provider '{provider}' not supported")


# =============================
# Text Path (for good quality PDFs)
# =============================
def process_pdf_text_path(pdf_path: str, cfg: Dict[str, Any], 
                         schema: Dict[str, Any],
                         selected_pages: Optional[set] = None):
    """Process PDF with text extraction + spatial relationships."""
    libs = _try_pdf_libs()
    if not libs["fitz"]:
        print("  PyMuPDF not available, falling back to vision path")
        process_pdf_vision_path(pdf_path, cfg, schema, selected_pages)
        return
    
    import fitz
    doc = fitz.open(pdf_path)
    
    for page_idx in range(1, doc.page_count + 1):
        if selected_pages and page_idx not in selected_pages:
            continue
        
        print(f"  Processing page {page_idx}/{doc.page_count} (text+spatial)...")
        
        # Extract text and vectors
        page_bundle = extract_text_and_vectors_fitz(pdf_path, page_idx)
        
        # Detect spatial relationships
        spatial_rel = detect_spatial_relationships(page_bundle, cfg)
        page_bundle.spatial_relationships = spatial_rel
        
        # Call LLM
        provider = cfg.get("text_provider", "openai")
        model = cfg.get("text_model", "gpt-4o")
        clients = get_llm_clients(cfg)
        
        if provider not in clients:
            raise RuntimeError(f"Provider {provider} not available. Check API keys.")
        
        data = call_llm_with_retry(provider, clients[provider], schema, [page_bundle], cfg, model)
        
        # Save output
        out_path = Path(cfg['output_dir']) / f"{Path(pdf_path).stem}_page_{page_idx}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"    ✓ Saved: {out_path}")
    
    doc.close()


# =============================
# Vision Path (for scanned/rasterized PDFs)
# =============================
def process_pdf_vision_path(pdf_path: str, cfg: Dict[str, Any], 
                           schema: Dict[str, Any],
                           selected_pages: Optional[set] = None):
    """Process PDF using vision/OCR path (ORIGINAL LOGIC from extract_drawings.py)."""
    work_bucket = Path(cfg['work_dir']) / Path(pdf_path).stem
    work_bucket.mkdir(parents=True, exist_ok=True)

    page_dpi = int(cfg.get("dpi_page", 300))
    images = pdf_to_images(pdf_path, str(work_bucket), dpi=page_dpi)

    split_mode = cfg.get("split_mode", "whitespace")
    backend = cfg.get('ocr_backend', 'tesseract')
    vision_mode = bool(cfg.get('vision_mode', False))

    for page_idx, page_img in enumerate(images, start=1):
        if selected_pages and page_idx not in selected_pages:
            continue

        print(f"  Processing page {page_idx}/{len(images)} (vision/OCR)...")

        # ----- segment crops for this page -----
        if split_mode == "whitespace":
            elem_dir = Path(work_bucket) / f"{Path(page_img).stem}_elements"
            element_images = crop_elements_by_whitespace(page_img, str(elem_dir), cfg)
            if not element_images:
                element_images = [page_img]
        elif split_mode == "manual":
            regs = cfg.get("manual_regions", {})
            element_images = []
            if str(page_idx) in regs:
                img = Image.open(page_img)
                for j, (x, y, w, h) in enumerate(regs[str(page_idx)], start=1):
                    crop = img.crop((x, y, x + w, y + h))
                    out = Path(work_bucket) / f"{Path(page_img).stem}_elem{j:02d}.png"
                    crop.save(out)
                    element_images.append(str(out))
            else:
                element_images = [page_img]
        else:
            element_images = [page_img]

        # Optional upscale
        if bool(cfg.get("upscale_crops", True)):
            target_dpi = int(cfg.get("target_crop_dpi", 550))
            scale = max(1.0, target_dpi / float(page_dpi))
            upscaled = []
            for p in element_images:
                out = Path(work_bucket) / (Path(p).stem + f"_x{scale:.2f}.png")
                upscale_image_if_needed(p, str(out), scale)
                upscaled.append(str(out))
            element_images = upscaled

        # ----- OCR or Vision call -----
        if not vision_mode:
            # OCR + text LLM
            page_bundles: List[PageBundle] = []
            for i, img_path in enumerate(element_images, start=1):
                if backend == 'tesseract':
                    text = ocr_image_tesseract(img_path, cfg.get('tesseract_lang', 'eng'), psm=6)
                elif backend == 'paddleocr':
                    text = ocr_image_paddle(img_path)
                else:
                    raise ValueError(f"Unknown ocr_backend: {backend}")
                page_bundles.append(PageBundle(
                    page_no=i,
                    sheet_hint=None,
                    ocr_text=text,
                    leaders=detect_leaders(text),
                    dimensions=detect_dimensions(text),
                    tables=[],
                    element_tag=Path(img_path).stem,
                    image_path=img_path
                ))
            
            provider = cfg.get("text_provider", "openai")
            model = cfg.get("text_model", "gpt-4o")
            clients = get_llm_clients(cfg)
            data = call_llm_with_retry(provider, clients[provider], schema, page_bundles, cfg, model)
        else:
            # Direct vision LLM
            provider = cfg.get("vision_provider", "openai")
            model = cfg.get("vision_model", "gpt-4o")
            data = call_llm_vision(schema, element_images, provider, model, cfg)

        # ----- save JSON per page -----
        out_path = Path(cfg['output_dir']) / f"{Path(pdf_path).stem}_page_{page_idx}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"    ✓ Saved: {out_path}")


# =============================
# Main processing
# =============================
def process_pdf(pdf_path: str, cfg: Dict[str, Any], schema: Dict[str, Any], selected_pages: Optional[set] = None):
    """Process PDF with automatic hybrid path selection."""
    maybe_disable_pil_bomb_check(cfg)
    
    processing_mode = cfg.get("processing_mode", "hybrid")
    
    if processing_mode == "hybrid":
        quality_metrics = assess_pdf_text_quality(pdf_path, cfg)
        
        if cfg.get("debug_quality_assessment", False):
            print(f"  PDF Quality Assessment:")
            print(f"    Text coverage: {quality_metrics['text_coverage']:.1%}")
            print(f"    Font quality: {quality_metrics['font_quality']:.1%}")
            print(f"    Has text layer: {quality_metrics['has_text_layer']}")
            print(f"    Decision: {quality_metrics['reason']}")
        
        use_text_path = quality_metrics["use_text_path"]
        if use_text_path:
            print(f"  ✓ Using text extraction path with spatial relationships")
            process_pdf_text_path(pdf_path, cfg, schema, selected_pages)
        else:
            print(f"  → Using vision path ({quality_metrics['reason']})")
            process_pdf_vision_path(pdf_path, cfg, schema, selected_pages)
    elif processing_mode == "text_only":
        print(f"  ✓ Using text extraction (forced)")
        process_pdf_text_path(pdf_path, cfg, schema, selected_pages)
    elif processing_mode == "vision_only":
        print(f"  ✓ Using vision path (forced)")
        process_pdf_vision_path(pdf_path, cfg, schema, selected_pages)
    else:
        raise ValueError(f"Unknown processing_mode: {processing_mode}")


def main(cfg: Dict[str, Any], selected_pages: Optional[set] = None, 
         pdf_override: Optional[str] = None):
    # Load schema
    with open(cfg['schema_path']) as f:
        schema = json.load(f)
    
    ensure_dirs(cfg)
    Path(cfg['output_dir']).mkdir(parents=True, exist_ok=True)
    
    if pdf_override:
        to_process = [pdf_override]
    else:
        in_dir = Path(cfg['input_dir'])
        to_process = [str(p) for p in in_dir.glob("*.pdf")]
    
    if not to_process:
        print(f"No PDFs found in {cfg['input_dir']}")
        return
    
    for pdf in to_process:
        print(f"\nProcessing {pdf}...")
        process_pdf(pdf, cfg, schema, selected_pages)
    
    print("\n✅ All done!")


if __name__ == "__main__":
    import yaml
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_enhanced.yaml")
    parser.add_argument("--pdf", help="Process specific PDF file")
    parser.add_argument("--pages", help="Comma-separated page numbers (e.g., 1,3,5)")
    args = parser.parse_args()
    
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    
    selected_pages = None
    if args.pages:
        selected_pages = {int(p.strip()) for p in args.pages.split(",")}
    
    main(cfg, selected_pages=selected_pages, pdf_override=args.pdf)


