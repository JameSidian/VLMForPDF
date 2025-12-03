#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced Drawing Extraction Pipeline

Improvements over extract_drawings.py:
- Spatial relationship detection (links text to geometry)
- Multi-model support (Claude 3.5 Sonnet, GPT-4o, Gemini)
- Enhanced vector extraction (rectangles, circles, patterns)
- Better context building for LLM
- Relationship-aware prompts
"""

import os, re, json, base64, argparse, math
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
from tenacity import retry, stop_after_attempt, wait_exponential

import numpy as np
import cv2

from pdf2image import convert_from_path
import pytesseract
from PIL import Image

# Import spatial relationship detector
from spatial_relationships import SpatialRelationshipDetector, SpatialRelationship

# LLM clients
from openai import OpenAI
try:
    from anthropic import Anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic package not installed. Claude models unavailable.")

try:
    import google.generativeai as genai
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False
    print("Warning: google-generativeai package not installed. Gemini models unavailable.")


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
    spatial_relationships: Optional[str] = None  # NEW


# =============================
# Regex helpers
# =============================
DIMENSION_RE = re.compile(r"(\d+'-\d+\"|\d+\"|\d+\s*mm|\d+\s*cm|\d+\s*m)\b", re.I)
LEADER_TOKENS = [
    "T/O WALL", "T/O FTG", "SEE CIVIL", "SEE PLAN", "FIN. GRADE",
    "NORTH SIDE GRADE", "SEE STRUCT", "SEE ARCH", "TYP", "SIMILAR"
]


# =============================
# PDF Library Detection
# =============================
def _try_pdf_libs():
    libs = {"fitz": None, "extract_pages": None, "pdfminer_layout": {}}
    try:
        import fitz  # PyMuPDF
        libs["fitz"] = fitz
    except Exception:
        pass
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer, LTLine, LTRect, LTCurve
        libs["extract_pages"] = extract_pages
        libs["pdfminer_layout"] = {
            "LTTextContainer": LTTextContainer,
            "LTLine": LTLine,
            "LTRect": LTRect,
            "LTCurve": LTCurve,
        }
    except Exception:
        pass
    return libs


# =============================
# Enhanced Vector Extraction
# =============================
def extract_vector_elements_enhanced(page, config: Dict = None) -> Dict[str, List]:
    """
    Enhanced vector extraction: lines, arcs, rectangles, circles, text styling.
    
    This extracts much more geometric information than the original.
    """
    config = config or {}
    elements = {
        "lines": [],
        "arcs": [],
        "rectangles": [],
        "circles": [],
        "text_styles": []
    }
    
    try:
        drawings = page.get_drawings()
        for drawing in drawings:
            # Extract stroke properties
            stroke_width = drawing.get("width", 1)
            stroke_color = drawing.get("color", None)
            fill = drawing.get("fill", None)
            
            for item in drawing.get("items", []):
                item_type = item[0]
                
                # Lines
                if item_type == "l":
                    p1, p2 = item[1], item[2]
                    line = {
                        "id": f"L{len(elements['lines'])+1}",
                        "p1": [float(p1.x), float(p1.y)],
                        "p2": [float(p2.x), float(p2.y)],
                        "stroke_width": float(stroke_width),
                        "color": stroke_color
                    }
                    # Classify line type
                    if config.get('classify_line_types'):
                        line['line_type'] = _classify_line_type(line, stroke_width)
                    elements["lines"].append(line)
                
                # Rectangles
                elif item_type == "re":
                    rect = drawing.get("rect", [0, 0, 0, 0])
                    elements["rectangles"].append({
                        "id": f"R{len(elements['rectangles'])+1}",
                        "bbox": [float(x) for x in rect],
                        "stroke_width": float(stroke_width),
                        "fill": fill,
                        "color": stroke_color
                    })
                
                # Curves/Arcs
                elif item_type in ["c", "v", "y"]:
                    bbox = drawing.get("rect", [0, 0, 0, 0])
                    elements["arcs"].append({
                        "id": f"A{len(elements['arcs'])+1}",
                        "kind": "curve" if item_type == "c" else "bezier",
                        "bbox": [float(x) for x in bbox],
                        "stroke_width": float(stroke_width)
                    })
                
                # Circles (detected from specific rect patterns)
                elif item_type == "o":  # oval/circle
                    rect = drawing.get("rect", [0, 0, 0, 0])
                    cx = (rect[0] + rect[2]) / 2
                    cy = (rect[1] + rect[3]) / 2
                    r = (rect[2] - rect[0]) / 2
                    elements["circles"].append({
                        "id": f"C{len(elements['circles'])+1}",
                        "cx": float(cx),
                        "cy": float(cy),
                        "r": float(r),
                        "stroke_width": float(stroke_width),
                        "fill": fill
                    })
    
    except Exception as e:
        print(f"    Warning: Enhanced vector extraction failed: {e}")
    
    # Extract text styling
    if config.get('extract_text_styling'):
        try:
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            elements["text_styles"].append({
                                "text": span["text"],
                                "font": span.get("font", ""),
                                "size": span.get("size", 0),
                                "flags": span.get("flags", 0),  # bold, italic, etc.
                                "bbox": span.get("bbox", [])
                            })
        except Exception as e:
            print(f"    Warning: Text styling extraction failed: {e}")
    
    return elements


def _classify_line_type(line: Dict, stroke_width: float) -> str:
    """Classify line as wall, dimension, leader, or grid"""
    # Thick lines are likely walls
    if stroke_width > 2.0:
        return "wall"
    
    # Very thin lines could be dimension or leader
    if stroke_width < 0.5:
        return "dimension_or_leader"
    
    # Medium thickness
    return "general"


# =============================
# Text Extraction with Bboxes
# =============================
def extract_text_with_bboxes(page) -> List[Dict]:
    """Extract text blocks with their bounding boxes"""
    text_blocks = []
    for b in page.get_text("blocks"):
        if len(b) >= 5 and str(b[4]).strip():
            x0, y0, x1, y1, text = b[:5]
            text_blocks.append({
                "id": f"T{len(text_blocks)+1}",
                "text": str(text).strip(),
                "bbox": [float(x0), float(y0), float(x1), float(y1)]
            })
    return text_blocks


# =============================
# PDF Quality Assessment
# =============================
def assess_pdf_text_quality(pdf_path: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Assess if PDF is suitable for text extraction"""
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
    
    for page_num in range(min(doc.page_count, 5)):
        page = doc.load_page(page_num)
        text_blocks = page.get_text_blocks()
        
        if text_blocks:
            metrics["has_text_layer"] = True
            total_text_blocks += len(text_blocks)
            
            text_area = 0
            for block in text_blocks:
                if len(block) >= 4:
                    x0, y0, x1, y1 = block[:4]
                    text_area += (x1 - x0) * (y1 - y0)
            
            page_area = page.rect.width * page.rect.height
            if page_area > 0:
                metrics["text_coverage"] += text_area / page_area
            
            full_text = page.get_text()
            total_chars += len(full_text)
            searchable_chars = len([c for c in full_text if c.isalnum() or c.isspace()])
            total_searchable_chars += searchable_chars
            
            try:
                fonts = page.get_fonts()
                if fonts:
                    embedded_fonts = sum(1 for f in fonts if len(f) > 3 and f[3])
                    metrics["font_quality"] += embedded_fonts / len(fonts)
            except:
                pass
    
    sampled_pages = min(doc.page_count, 5)
    doc.close()
    if sampled_pages > 0:
        metrics["text_coverage"] /= sampled_pages
        metrics["font_quality"] /= sampled_pages
    
    if total_chars > 0:
        metrics["searchable_text_ratio"] = total_searchable_chars / total_chars
    
    if not metrics["has_text_layer"]:
        metrics["reason"] = "No searchable text layer found"
    elif metrics["text_coverage"] < min_text_coverage:
        metrics["reason"] = f"Text coverage too low: {metrics['text_coverage']:.1%}"
    elif metrics["font_quality"] < min_font_quality:
        metrics["reason"] = f"Font quality too low: {metrics['font_quality']:.1%}"
    elif total_text_blocks < 5:
        metrics["reason"] = f"Too few text blocks: {total_text_blocks}"
    else:
        metrics["use_text_path"] = True
        metrics["reason"] = "Good text quality detected"
    
    return metrics


# =============================
# Helper Functions
# =============================
def ensure_dirs(cfg: Dict[str, Any]):
    for key in ["input_dir", "output_dir", "work_dir"]:
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)

def maybe_disable_pil_bomb_check(cfg: Dict[str, Any]):
    if bool(cfg.get("disable_pil_bomb_check", False)):
        Image.MAX_IMAGE_PIXELS = None

def pdf_to_images(pdf_path: str, work_dir: str, dpi: int = 400, cfg: Dict = None) -> List[str]:
    """
    Convert PDF pages to images with high quality settings.
    Uses 400 DPI default (up from 300) for better quality.
    Saves as lossless PNG with no compression.
    """
    poppler_path = cfg.get("poppler_path") if cfg else None
    
    if poppler_path:
        # Check if path exists
        if not os.path.exists(poppler_path):
            raise FileNotFoundError(
                f"Poppler path not found: {poppler_path}\n"
                f"Please install Poppler from: https://github.com/oschwartz10612/poppler-windows/releases\n"
                f"Then update 'poppler_path' in your config file to point to the 'bin' folder.\n"
                f"Example: poppler_path: \"C:\\path\\to\\poppler\\Library\\bin\""
            )
        print(f"  Using Poppler path: {poppler_path}")
        pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
    else:
        print("  Warning: No poppler_path specified in config. Trying system PATH...")
        pages = convert_from_path(pdf_path, dpi=dpi)
    image_paths = []
    for i, img in enumerate(pages):
        out = Path(work_dir) / f"{Path(pdf_path).stem}_p{i+1:03d}.png"
        # Save as lossless PNG with no compression
        img.save(out, format='PNG', compress_level=0, optimize=False)
        image_paths.append(str(out))
    return image_paths

def detect_dimensions(text: str) -> List[str]:
    return sorted(set(m.group(1) for m in DIMENSION_RE.finditer(text)))

def detect_leaders(text: str) -> List[str]:
    return sorted({tok for tok in LEADER_TOKENS if tok in text})


# =============================
# LLM Client Management
# =============================
def get_llm_clients(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Get all available LLM clients"""
    clients = {}
    
    # OpenAI
    api_key = cfg.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    if api_key:
        clients['openai'] = OpenAI(api_key=api_key)
    
    # Anthropic (Claude)
    if ANTHROPIC_AVAILABLE:
        api_key = cfg.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY")
        if api_key:
            clients['anthropic'] = Anthropic(api_key=api_key)
    
    # Google (Gemini)
    if GOOGLE_AVAILABLE:
        api_key = cfg.get("google_api_key") or os.getenv("GOOGLE_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            clients['google'] = genai
    
    return clients


# =============================
# Multi-Model LLM Calls
# =============================
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def call_llm_with_retry(client_name: str, client, schema: Dict[str, Any], 
                       pages: List[PageBundle], model: str, 
                       cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call LLM with retry logic"""
    if client_name == 'anthropic':
        return call_llm_claude(client, schema, pages, model, cfg)
    elif client_name == 'google':
        return call_llm_gemini(client, schema, pages, model, cfg)
    else:  # openai
        return call_llm_openai(client, schema, pages, model, cfg)


def call_llm_openai(client: OpenAI, schema: Dict[str, Any], 
                   pages: List[PageBundle], model: str,
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call OpenAI models (GPT-4o, etc.)"""
    payload = {"pages": [asdict(p) for p in pages]}
    
    instructions = build_llm_instructions(pages, cfg)
    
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
    return json.loads(resp.choices[0].message.content)


def call_llm_claude(client, schema: Dict[str, Any],
                   pages: List[PageBundle], model: str,
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call Claude models (best for technical drawings)"""
    payload = {"pages": [asdict(p) for p in pages]}
    instructions = build_llm_instructions(pages, cfg)
    
    message = client.messages.create(
        model=model,
        max_tokens=8000,
        messages=[
            {
                "role": "user",
                "content": f"{instructions}\n\nData:\n{json.dumps(payload)}"
            }
        ]
    )
    
    # Claude doesn't support structured outputs natively, so we parse JSON
    response_text = message.content[0].text
    # Extract JSON from response (Claude may wrap it in markdown)
    json_match = re.search(r'```json\n(.*?)\n```', response_text, re.DOTALL)
    if json_match:
        return json.loads(json_match.group(1))
    return json.loads(response_text)


def call_llm_gemini(client, schema: Dict[str, Any],
                   pages: List[PageBundle], model: str,
                   cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Call Gemini models"""
    payload = {"pages": [asdict(p) for p in pages]}
    instructions = build_llm_instructions(pages, cfg)
    
    model_instance = client.GenerativeModel(model)
    response = model_instance.generate_content(
        f"{instructions}\n\nData:\n{json.dumps(payload)}"
    )
    
    # Extract JSON from response
    response_text = response.text
    json_match = re.search(r'```json\n(.*?)\n```', response_text, re.DOTALL)
    if json_match:
        return json.loads(json_match.group(1))
    return json.loads(response_text)


def build_llm_instructions(pages: List[PageBundle], cfg: Dict[str, Any]) -> str:
    """Build comprehensive instructions for LLM including spatial context"""
    instructions = [
        "You are a structural-drawing interpreter. Output only JSON that matches the provided schema.",
        "",
        "Extract: title block, general notes, plans, sections/details, dimensions, rebar callouts, ",
        "and design tables. Use numeric units as shown. Unknown/illegible -> null.",
        "",
        "IMPORTANT: Use the SPATIAL RELATIONSHIPS provided to understand which text refers to which geometry.",
        ""
    ]
    
    # Add spatial relationship context from first page (they all have it)
    if pages and pages[0].spatial_relationships:
        instructions.append("=== SPATIAL RELATIONSHIPS ===")
        instructions.append(pages[0].spatial_relationships)
        instructions.append("")
        instructions.append("Use these relationships to:")
        instructions.append("- Link dimension text to the elements they measure")
        instructions.append("- Link labels to the shapes they name")
        instructions.append("- Link annotations to referenced details")
        instructions.append("- Understand spatial context of notes")
        instructions.append("")
    
    instructions.append("Return JSON only—no prose, no markdown.")
    
    return "\n".join(instructions)


def build_structural_analysis_instructions(image_info: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    """Build instructions for structural analysis extraction"""
    pdf_name = image_info.get('pdf_name', 'Unknown')
    page_num = image_info.get('page_number', 0)
    image_type = image_info.get('image_type', 'crop')
    is_full_page = image_type == 'full_page'
    
    instructions = [
        "You are a structural engineering expert analyzing technical drawings.",
        "Provide a detailed summary and extract structural information from the image.",
        "",
        f"Context: This is {image_type} from page {page_num} of PDF: {pdf_name}",
        "",
        "TASKS:",
        "1. Provide a DETAILED SUMMARY describing what you see in the image",
        "2. Extract structural information into the JSON schema",
        "3. Use null for any field where information is not visible or unclear",
        "",
        "EXTRACTION GUIDELINES:",
        "",
        "LATERAL RESISTING SYSTEM:",
        "- Identify: bracing, shearwall, moment_frame, or mixed",
        "- Look for: diagonal braces, shear walls, moment connections",
        "",
        "DETAILS AND KEY FEATURES:",
        "- Identify: retaining_wall, underpinning, atrium, attachment, moment_connection, foundation, column, beam, slab",
        "- Note any special structural features visible",
        "",
        "MATERIALS:",
        "- Identify: wood, steel, concrete, composite, masonry",
        "- Look for material callouts, notes, or visual characteristics",
        "",
        "SECTIONS:",
        "- Identify: w_members, glulam, concrete_beams, floating_slab, trusses, joists, columns, footings, walls",
        "- Note structural member types and shapes",
        "",
        "LEVELS:",
        "- Identify: ground_level, level_1, level_2, roof, basement, mezzanine",
        "- Look for level markers, floor plans, or elevation indicators",
        "",
        "METADATA:",
        "- Extract: location, dimensions, project_type (industrial/commercial/residential), client",
        "- Look in title blocks, notes, or annotations",
        "",
        "IMPORTANT:",
        "- Be thorough in the summary - describe all visible structural elements",
        "- If information is not visible, use null (do not guess)",
        "- Link this image to its page number and PDF name in the JSON",
        "- For crops: note that this is a detail view of a larger page",
        "",
        "Return JSON only—no prose, no markdown."
    ]
    
    return "\n".join(instructions)


# =============================
# OCR helpers
# =============================
def ocr_image_tesseract(img_path: str, lang: str = 'eng', psm: int = 6) -> str:
    """OCR using Tesseract."""
    img = Image.open(img_path)
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")


def ocr_image_paddle(img_path: str) -> str:
    """OCR using PaddleOCR."""
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        raise RuntimeError("PaddleOCR not installed. Install with: pip install paddleocr")
    
    ocr = PaddleOCR(use_angle_cls=True, lang='en')
    result = ocr.ocr(img_path, cls=True)
    lines = []
    if result and result[0]:
        for line in result[0]:
            if len(line) >= 2:
                lines.append(line[1][0])
    return "\n".join(lines)


def upscale_image_if_needed(in_path: str, out_path: str, scale: float):
    """
    Upscale image if needed with high quality settings.
    Uses lossless PNG with no compression.
    """
    img = Image.open(in_path)
    if scale <= 1.01:
        img.save(out_path, format='PNG', compress_level=0, optimize=False)
        return
    w, h = img.size
    img = img.resize((int(w*scale), int(h*scale)), resample=Image.LANCZOS)
    # Save with no compression to preserve quality
    img.save(out_path, format='PNG', compress_level=0, optimize=False)


# =============================
# Whitespace segmentation helpers
# =============================
def _binarize_for_whitespace(img_bgr: np.ndarray) -> np.ndarray:
    """Binarize image for whitespace detection."""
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
    """Ignore edge bands in whitespace detection."""
    h, w = mask.shape[:2]
    rb = int(w * float(cfg.get("ws_ignore_right_band_frac", 0.0)))
    tb = int(h * float(cfg.get("ws_ignore_top_band_frac", 0.0)))
    bb = int(h * float(cfg.get("ws_ignore_bottom_band_frac", 0.0)))
    if rb > 0: mask[:, w-rb:w] = 255
    if tb > 0: mask[0:tb, :] = 255
    if bb > 0: mask[h-bb:h, :] = 255
    return mask


def _merge_overlaps(boxes: List[tuple], iou_threshold: float = 0.22) -> List[tuple]:
    """Merge overlapping boxes."""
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
    """Grow box to whitespace boundaries."""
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


def crop_elements_by_whitespace(img_path: str, out_dir: str, cfg: Dict[str, Any], 
                                pdf_path: Optional[str] = None, page_num: Optional[int] = None) -> List[str]:
    """
    Segment drawing into elements using whitespace detection.
    
    If pdf_path and page_num are provided, crops directly from PDF for maximum quality.
    Otherwise, uses the pre-saved image (lower quality due to double save).
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    # Option 1: Crop directly from PDF (best quality, no double save)
    if pdf_path and page_num is not None and cfg.get("crop_from_pdf", True):
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(pdf_path)
            page = doc.load_page(page_num)
            
            # First, detect regions using the saved image (for whitespace detection)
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
                doc.close()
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
            
            # Get PDF page dimensions to convert pixel coordinates
            pdf_rect = page.rect
            pdf_w, pdf_h = pdf_rect.width, pdf_rect.height
            scale_x = pdf_w / w
            scale_y = pdf_h / h
            
            # Crop directly from PDF at high DPI
            crop_dpi = int(cfg.get("crop_dpi", 600))  # High DPI for crops
            crops = []
            for i, (x, y, ww, hh) in enumerate(grown, start=1):
                # Convert pixel coordinates to PDF coordinates
                pdf_x = x * scale_x
                pdf_y = y * scale_y
                pdf_w = ww * scale_x
                pdf_h = hh * scale_y
                
                # Create rectangle in PDF coordinates
                rect = fitz.Rect(pdf_x, pdf_y, pdf_x + pdf_w, pdf_y + pdf_h)
                
                # Get pixmap directly from PDF at high DPI
                pix = page.get_pixmap(clip=rect, dpi=crop_dpi)
                
                out = Path(out_dir) / f"{Path(img_path).stem}_ws{i:02d}.png"
                # Save directly from PDF (single save, maximum quality)
                pix.save(str(out))
                crops.append(str(out))
            
            # Debug overlay
            if cfg.get("ws_debug_overlays", False):
                overlay = img.copy()
                for (x, y, ww, hh) in grown:
                    cv2.rectangle(overlay, (x, y), (x+ww, y+hh), (40, 200, 40), 6)
                cv2.imwrite(str(Path(out_dir) / f"{Path(img_path).stem}_ws_overlay.png"), overlay,
                           [cv2.IMWRITE_PNG_COMPRESSION, 0])
            
            doc.close()
            return crops
            
        except Exception as e:
            print(f"    Warning: Direct PDF cropping failed ({e}), falling back to image cropping")
            # Fall through to image-based cropping
    
    # Option 2: Crop from saved image (fallback, lower quality)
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
        # Save with no compression to preserve quality
        cv2.imwrite(str(out), crop, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        crops.append(str(out))

    if cfg.get("ws_debug_overlays", False):
        overlay = img.copy()
        for (x, y, ww, hh) in grown:
            cv2.rectangle(overlay, (x, y), (x+ww, y+hh), (40, 200, 40), 6)
        # Save debug overlay with no compression
        cv2.imwrite(str(Path(out_dir) / f"{Path(img_path).stem}_ws_overlay.png"), overlay, 
                   [cv2.IMWRITE_PNG_COMPRESSION, 0])

    return crops


# =============================
# Main Processing - Text Path
# =============================
def process_pdf_text_path_enhanced(pdf_path: str, cfg: Dict[str, Any], 
                                  schema: Dict[str, Any],
                                  selected_pages: Optional[set] = None) -> List[str]:
    """Enhanced text extraction with spatial relationships"""
    libs = _try_pdf_libs()
    if not libs["fitz"]:
        raise RuntimeError("PyMuPDF required for text extraction path")
    
    work_bucket = Path(cfg['work_dir']) / Path(pdf_path).stem
    work_bucket.mkdir(parents=True, exist_ok=True)
    
    output_files = []
    clients = get_llm_clients(cfg)
    
    # Initialize spatial relationship detector
    spatial_config = cfg.get('spatial_relationships', {})
    spatial_detector = SpatialRelationshipDetector(spatial_config)
    
    # Determine which model to use
    models = cfg.get('models', {})
    if models.get('use_claude_for_technical') and 'anthropic' in clients:
        client_name = 'anthropic'
        model = models.get('vision_primary', 'claude-3-5-sonnet-20241022')
        client = clients['anthropic']
    elif 'openai' in clients:
        client_name = 'openai'
        model = models.get('vision_fallback', 'gpt-4o')
        client = clients['openai']
    else:
        raise RuntimeError("No LLM client available")
    
    print(f"  Using {client_name} model: {model}")
    
    try:
        doc = libs["fitz"].open(pdf_path)
        
        for page_num in range(doc.page_count):
            if selected_pages and (page_num + 1) not in selected_pages:
                continue
            
            print(f"  Processing page {page_num + 1}/{doc.page_count} (enhanced text extraction)...")
            
            page = doc.load_page(page_num)
            
            # Extract text with bounding boxes
            text_blocks = extract_text_with_bboxes(page)
            full_text = page.get_text()
            
            # Extract enhanced vector elements
            vector_config = cfg.get('vector_extraction', {})
            vector_elements = extract_vector_elements_enhanced(page, vector_config)
            
            print(f"    Extracted: {len(text_blocks)} text blocks, "
                  f"{len(vector_elements['lines'])} lines, "
                  f"{len(vector_elements['rectangles'])} rectangles, "
                  f"{len(vector_elements['circles'])} circles")
            
            # Detect spatial relationships
            spatial_relationships = []
            if spatial_config.get('enabled', True):
                print(f"    Detecting spatial relationships...")
                spatial_relationships = spatial_detector.detect_relationships(
                    text_blocks, vector_elements
                )
                print(f"    Found {len(spatial_relationships)} spatial relationships")
                
                # Build context string for LLM
                spatial_context = spatial_detector.build_relationship_context(
                    spatial_relationships,
                    max_relationships=30
                )
            else:
                spatial_context = None
            
            # Create PageBundle
            page_bundle = PageBundle(
                page_no=page_num + 1,
                sheet_hint=None,
                ocr_text=full_text,
                leaders=detect_leaders(full_text),
                dimensions=detect_dimensions(full_text),
                tables=[],  # TODO: table extraction
                element_tag=f"page_{page_num+1}_enhanced",
                spatial_relationships=spatial_context
            )
            
            # Call LLM with spatial context
            print(f"    Calling {client_name} LLM...")
            data = call_llm_with_retry(
                client_name, client, schema, [page_bundle], model, cfg
            )
            
            # Enhance output with extracted data
            data.setdefault('primitives', {}).update(vector_elements)
            data['spatial_relationships_detected'] = [
                {
                    'text_id': r.text_id,
                    'text': r.text_content,
                    'geometry_id': r.geometry_id,
                    'geometry_type': r.geometry_type,
                    'relationship_type': r.relationship_type,
                    'distance': r.distance,
                    'confidence': r.confidence
                }
                for r in spatial_relationships
            ]
            
            # Save JSON
            out_path = Path(cfg['output_dir']) / f"{Path(pdf_path).stem}_page_{page_num + 1}_enhanced.json"
            with open(out_path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"    Saved: {out_path}")
            output_files.append(str(out_path))
        
        doc.close()
        
    except Exception as e:
        print(f"  Enhanced text extraction failed: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    return output_files


# =============================
# Main Processing - Vision Path
# =============================
def call_llm_vision_enhanced(schema: Dict[str, Any], image_paths: List[str], 
                            cfg: Dict[str, Any], image_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Call vision LLM with images."""
    clients = get_llm_clients(cfg)
    provider = cfg.get("vision_provider", "openai")
    model = cfg.get("vision_model", "gpt-4o")
    
    # Use structural analysis instructions if schema is for structural analysis
    use_structural_analysis = cfg.get("use_structural_analysis", False)
    if use_structural_analysis and image_info:
        instructions = build_structural_analysis_instructions(image_info, cfg)
    else:
        instructions = (
            "You are a structural-drawing interpreter. Output only JSON that matches the provided schema.\n"
            "From images, extract title block, general notes, plans, sections/details, scales/dimensions, "
            "rebar sizes/spacings, covers, footing/stem dims, and drainage notes. Unknown -> null. "
            "Pay special attention to how text and linework relate to each other spatially. "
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
            # Detect image type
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
        raise ValueError(f"Vision provider '{provider}' not supported for vision mode")


def process_pdf_vision_path_enhanced(pdf_path: str, cfg: Dict[str, Any], 
                                    schema: Dict[str, Any],
                                    selected_pages: Optional[set] = None) -> List[str]:
    """Process PDF using vision/OCR path with spatial relationship detection."""
    work_bucket = Path(cfg['work_dir']) / Path(pdf_path).stem
    work_bucket.mkdir(parents=True, exist_ok=True)
    
    page_dpi = int(cfg.get("dpi_page", 400))  # Increased default from 300 to 400 for better quality
    images = pdf_to_images(pdf_path, str(work_bucket), dpi=page_dpi, cfg=cfg)
    
    split_mode = cfg.get("split_mode", "whitespace")
    backend = cfg.get('ocr_backend', 'tesseract')
    vision_mode = bool(cfg.get('vision_mode', False))
    
    output_files = []
    
    for page_idx, page_img in enumerate(images, start=1):
        if selected_pages and page_idx not in selected_pages:
            continue
        
        print(f"  Processing page {page_idx}/{len(images)} (vision/OCR)...")
        
        # Segment crops for this page
        if split_mode == "whitespace":
            elem_dir = Path(work_bucket) / f"{Path(page_img).stem}_elements"
            # Pass PDF path and page number for direct PDF cropping (better quality)
            element_images = crop_elements_by_whitespace(page_img, str(elem_dir), cfg, 
                                                         pdf_path=pdf_path, page_num=page_idx-1)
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
                    # Save with no compression to preserve quality
                    crop.save(out, format='PNG', compress_level=0, optimize=False)
                    element_images.append(str(out))
            else:
                element_images = [page_img]
        else:
            element_images = [page_img]
        
        # Optional upscale
        if bool(cfg.get("upscale_crops", True)):
            target_dpi = int(cfg.get("target_crop_dpi", 600))  # Increased from 550 to 600 for better quality
            scale = max(1.0, target_dpi / float(page_dpi))
            upscaled = []
            for p in element_images:
                out = Path(work_bucket) / (Path(p).stem + f"_x{scale:.2f}.png")
                upscale_image_if_needed(p, str(out), scale)
                upscaled.append(str(out))
            element_images = upscaled
        
        # OCR or Vision call
        if not vision_mode:
            # OCR mode - extract text, then call text LLM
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
                    image_path=img_path,
                    vector_elements={},
                    spatial_relationships=None
                ))
            
            # Call text LLM
            provider = cfg.get("text_provider", "openai")
            model = cfg.get("text_model", "gpt-4o")
            data = call_llm_with_retry(provider, get_llm_clients(cfg)[provider], 
                                      schema, page_bundles, cfg)
        else:
            # Vision mode - call vision LLM directly
            data = call_llm_vision_enhanced(schema, element_images, cfg)
        
        # Save JSON per page
        out_path = Path(cfg['output_dir']) / f"{Path(pdf_path).stem}_page_{page_idx}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"    ✓ Saved: {out_path}")
        output_files.append(str(out_path))
    
    return output_files


def process_pdf_structural_analysis(pdf_path: str, cfg: Dict[str, Any], 
                                   schema: Dict[str, Any],
                                   selected_pages: Optional[set] = None) -> List[str]:
    """
    Process PDF with structural analysis extraction.
    Creates linked JSON structure with full pages and crops.
    """
    from datetime import datetime
    
    work_bucket = Path(cfg['work_dir']) / Path(pdf_path).stem
    work_bucket.mkdir(parents=True, exist_ok=True)
    
    page_dpi = int(cfg.get("dpi_page", 400))
    images = pdf_to_images(pdf_path, str(work_bucket), dpi=page_dpi, cfg=cfg)
    
    split_mode = cfg.get("split_mode", "whitespace")
    clients = get_llm_clients(cfg)
    provider = cfg.get("vision_provider", "openai")
    model = cfg.get("vision_model", "gpt-4o")
    
    pdf_name = Path(pdf_path).stem
    pdf_file = Path(pdf_path).name
    
    output_files = []
    
    # Process each page
    for page_idx, page_img in enumerate(images, start=1):
        if selected_pages and page_idx not in selected_pages:
            continue
        
        print(f"  Processing page {page_idx}/{len(images)} for structural analysis...")
        
        # Initialize page-level JSON structure
        page_data = {
            "document": {
                "file": pdf_file,
                "file_name": pdf_name,
                "total_pages": len(images),
                "project_type": None,
                "client": None,
                "location": None
            },
            "page": {
                "page_number": page_idx,
                "page_id": f"{pdf_name}_page_{page_idx}",
                "summary": None,
                "overview": {
                    "key_elements": [],
                    "drawing_type": None,
                    "scale": None
                }
            },
            "images": [],
            "metadata": {
                "extraction_timestamp": datetime.now().isoformat(),
                "processing_mode": "structural_analysis",
                "dpi": page_dpi
            }
        }
        
        # Process full page image first
        print(f"    Analyzing full page image...")
        full_page_info = {
            "pdf_name": pdf_name,
            "page_number": page_idx,
            "image_type": "full_page",
            "image_path": page_img
        }
        
        try:
            full_page_result = call_llm_vision_enhanced(
                schema, [page_img], cfg, image_info=full_page_info
            )
            
            # Extract page-level info from full page analysis
            if "page" in full_page_result:
                page_data["page"]["summary"] = full_page_result["page"].get("summary")
                if "overview" in full_page_result["page"]:
                    page_data["page"]["overview"].update(full_page_result["page"]["overview"])
            
            if "document" in full_page_result:
                page_data["document"].update({
                    k: v for k, v in full_page_result["document"].items() 
                    if v is not None
                })
            
            # Add full page image to images array
            full_page_image = {
                "image_id": f"{pdf_name}_page_{page_idx}_full",
                "image_path": page_img,
                "image_type": "full_page",
                "linked_to_page": page_idx,
                "linked_to_pdf": pdf_name,
                "summary": full_page_result.get("images", [{}])[0].get("summary") if full_page_result.get("images") else None,
                "structural_analysis": full_page_result.get("images", [{}])[0].get("structural_analysis", {}) if full_page_result.get("images") else {},
                "bbox": None
            }
            page_data["images"].append(full_page_image)
            
        except Exception as e:
            print(f"    Warning: Full page analysis failed: {e}")
            # Add full page image entry anyway
            page_data["images"].append({
                "image_id": f"{pdf_name}_page_{page_idx}_full",
                "image_path": page_img,
                "image_type": "full_page",
                "linked_to_page": page_idx,
                "linked_to_pdf": pdf_name,
                "summary": None,
                "structural_analysis": {},
                "bbox": None
            })
        
        # Segment crops for this page
        element_images = []
        if split_mode == "whitespace":
            elem_dir = Path(work_bucket) / f"{Path(page_img).stem}_elements"
            element_images = crop_elements_by_whitespace(page_img, str(elem_dir), cfg, 
                                                         pdf_path=pdf_path, page_num=page_idx-1)
            if not element_images:
                element_images = []
        elif split_mode == "manual":
            regs = cfg.get("manual_regions", {})
            if str(page_idx) in regs:
                img = Image.open(page_img)
                for j, (x, y, w, h) in enumerate(regs[str(page_idx)], start=1):
                    crop = img.crop((x, y, x + w, y + h))
                    out = Path(work_bucket) / f"{Path(page_img).stem}_elem{j:02d}.png"
                    crop.save(out, format='PNG', compress_level=0, optimize=False)
                    element_images.append(str(out))
        
        # Process each crop image
        for crop_idx, crop_img in enumerate(element_images, start=1):
            print(f"    Analyzing crop {crop_idx}/{len(element_images)}...")
            
            crop_info = {
                "pdf_name": pdf_name,
                "page_number": page_idx,
                "image_type": "crop",
                "image_path": crop_img
            }
            
            try:
                crop_result = call_llm_vision_enhanced(
                    schema, [crop_img], cfg, image_info=crop_info
                )
                
                # Extract crop image data
                crop_image_data = {
                    "image_id": f"{pdf_name}_page_{page_idx}_crop_{crop_idx}",
                    "image_path": crop_img,
                    "image_type": "crop",
                    "linked_to_page": page_idx,
                    "linked_to_pdf": pdf_name,
                    "summary": crop_result.get("images", [{}])[0].get("summary") if crop_result.get("images") else None,
                    "structural_analysis": crop_result.get("images", [{}])[0].get("structural_analysis", {}) if crop_result.get("images") else {},
                    "bbox": None  # Could extract from crop filename if needed
                }
                page_data["images"].append(crop_image_data)
                
            except Exception as e:
                print(f"    Warning: Crop {crop_idx} analysis failed: {e}")
                # Add crop entry anyway
                page_data["images"].append({
                    "image_id": f"{pdf_name}_page_{page_idx}_crop_{crop_idx}",
                    "image_path": crop_img,
                    "image_type": "crop",
                    "linked_to_page": page_idx,
                    "linked_to_pdf": pdf_name,
                    "summary": None,
                    "structural_analysis": {},
                    "bbox": None
                })
        
        # Save JSON per page
        out_path = Path(cfg['output_dir']) / f"{pdf_name}_page_{page_idx}_structural.json"
        with open(out_path, "w") as f:
            json.dump(page_data, f, indent=2)
        print(f"    ✓ Saved: {out_path}")
        output_files.append(str(out_path))
    
    return output_files


# =============================
# Main Entry Point
# =============================
def process_pdf_enhanced(pdf_path: str, cfg: Dict[str, Any], 
                        schema: Dict[str, Any],
                        selected_pages: Optional[set] = None):
    """Main processing with quality assessment"""
    maybe_disable_pil_bomb_check(cfg)
    
    # Check if structural analysis mode is enabled
    if cfg.get("use_structural_analysis", False):
        print(f"  → Using structural analysis mode")
        return process_pdf_structural_analysis(pdf_path, cfg, schema, selected_pages)
    
    processing_mode = cfg.get("processing_mode", "hybrid")
    
    if processing_mode == "hybrid":
        quality_metrics = assess_pdf_text_quality(pdf_path, cfg)
        
        if cfg.get("debug_quality_assessment", False):
            print(f"  PDF Quality Assessment:")
            print(f"    Text coverage: {quality_metrics['text_coverage']:.1%}")
            print(f"    Font quality: {quality_metrics['font_quality']:.1%}")
            print(f"    Decision: {quality_metrics['reason']}")
        
        use_text_path = quality_metrics["use_text_path"]
        if use_text_path:
            print(f"  ✓ Using enhanced text extraction path")
            process_pdf_text_path_enhanced(pdf_path, cfg, schema, selected_pages)
        else:
            print(f"  → Text quality insufficient, using vision/OCR path")
            process_pdf_vision_path_enhanced(pdf_path, cfg, schema, selected_pages)
    elif processing_mode == "text_only":
        print(f"  ✓ Using enhanced text extraction (forced)")
        process_pdf_text_path_enhanced(pdf_path, cfg, schema, selected_pages)
    elif processing_mode == "vision_only":
        print(f"  ✓ Using vision/OCR path (forced)")
        process_pdf_vision_path_enhanced(pdf_path, cfg, schema, selected_pages)
    else:
        raise ValueError(f"Unknown processing_mode: {processing_mode}")


def main(cfg: Dict[str, Any], selected_pages: Optional[set] = None, 
         pdf_override: Optional[str] = None):
    # Load schema - use structural analysis schema if enabled
    if cfg.get("use_structural_analysis", False):
        schema_path = cfg.get("schema_path_structural", "schema_structural_analysis.json")
        print(f"  Using structural analysis schema: {schema_path}")
    else:
        schema_path = cfg['schema_path']
    
    with open(schema_path) as f:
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
        process_pdf_enhanced(pdf, cfg, schema, selected_pages)


# =============================
# CLI
# =============================
if __name__ == "__main__":
    import yaml
    
    # Hardcoded settings
    HARDCODED_PDF = "in/2021-0554-10_165 Courtland.pdf"
    HARDCODED_CONFIG = "config_structural_analysis.yaml"
    
    with open(HARDCODED_CONFIG, "r") as f:
        cfg = yaml.safe_load(f)
    
    # Parse pages if needed (optional)
    selected_pages = None
    # Uncomment below if you want to process specific pages:
    # selected_pages = {1}  # Example: only process page 1
    
    main(cfg, selected_pages=selected_pages, pdf_override=HARDCODED_PDF)

