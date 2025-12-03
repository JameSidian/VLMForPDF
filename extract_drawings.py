#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, base64, argparse
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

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

# OpenAI client
from openai import OpenAI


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


# =============================
# Regex helpers
# =============================
DIMENSION_RE = re.compile(r"(\d+'-\d+\"|\d+\"|\d+\s*mm|\d+\s*cm|\d+\s*m)\b", re.I)
LEADER_TOKENS = [
    "T/O WALL", "T/O FTG", "SEE CIVIL", "SEE PLAN", "FIN. GRADE",
    "NORTH SIDE GRADE", "SEE STRUCT", "SEE ARCH"
]


# =============================
# Step 1 — Vector/Text extraction (skeletons)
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

def _page_json_skeleton(pdf_name: str, page_index: int, page_size=None) -> Dict[str, Any]:
    return {
        "doc": {"file": pdf_name, "project": None, "unit_hint": None,
                "page_size": list(page_size) if page_size else None},
        "sheet": {"id": None, "title": None, "index": page_index + 1, "rev": None},
        "views": [],
        "primitives": {"texts": [], "lines": [], "arcs": [], "symbols": []},
        "entities": [],
        "dimensions": [],
        "callouts": [],
        "notes": [],
        "relations": [],
        "confidences": {"entities": {}, "dimensions": {}, "callouts": {}}
    }

def _fitz_iter_pages(fitz, pdf_path: Path):
    doc = fitz.open(pdf_path.as_posix())
    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            w, h = page.rect.width, page.rect.height
            js = _page_json_skeleton(pdf_path.name, i, (w, h))
            # text blocks
            texts = []
            for b in page.get_text("blocks"):
                if len(b) >= 5 and str(b[4]).strip():
                    x0, y0, x1, y1, text = b[:5]
                    texts.append({
                        "id": f"T{len(texts)+1}",
                        "text": str(text).strip(),
                        "bbox": [float(x0), float(y0), float(x1), float(y1)],
                        "font": None
                    })
            js["primitives"]["texts"] = texts
            # simple line/curve sampling
            lines, arcs = [], []
            try:
                for path in page.get_drawings():
                    for item in path["items"]:
                        if item[0] == "l":  # line
                            p1, p2 = item[1], item[2]
                            lines.append({
                                "id": f"L{len(lines)+1}",
                                "p1": [float(p1[0]), float(p1[1])],
                                "p2": [float(p2[0]), float(p2[1])]
                            })
                        elif item[0] in ("c", "v", "y"):  # curve-ish
                            arcs.append({
                                "id": f"A{len(arcs)+1}",
                                "kind": "curve",
                                "points": [list(map(float, pt)) for pt in item[1:]]
                            })
            except Exception:
                pass
            js["primitives"]["lines"] = lines
            js["primitives"]["arcs"] = arcs
            yield i, js
    finally:
        doc.close()

def _pdfminer_iter_pages(extract_pages, layout_mod, pdf_path: Path):
    LTTextContainer = layout_mod["LTTextContainer"]
    LTLine = layout_mod["LTLine"]
    LTRect = layout_mod["LTRect"]
    LTCurve = layout_mod["LTCurve"]

    for i, layout in enumerate(extract_pages(pdf_path.as_posix())):
        try:
            w, h = float(layout.width), float(layout.height)
        except Exception:
            w, h = None, None
        js = _page_json_skeleton(pdf_path.name, i, (w, h))
        texts, lines, arcs = [], [], []
        for el in layout:
            if isinstance(el, LTTextContainer):
                txt = el.get_text().strip()
                if txt:
                    texts.append({
                        "id": f"T{len(texts)+1}",
                        "text": txt,
                        "bbox": [float(el.x0), float(el.y0), float(el.x1), float(el.y1)],
                        "font": None
                    })
            elif isinstance(el, LTLine):
                lines.append({
                    "id": f"L{len(lines)+1}",
                    "p1": [float(el.x0), float(el.y0)],
                    "p2": [float(el.x1), float(el.y1)]
                })
            elif isinstance(el, (LTRect, LTCurve)):
                arcs.append({
                    "id": f"A{len(arcs)+1}",
                    "kind": el.__class__.__name__,
                    "bbox": [float(el.x0), float(el.y0), float(el.x1), float(el.y1)]
                })
        js["primitives"]["texts"] = texts
        js["primitives"]["lines"] = lines
        js["primitives"]["arcs"] = arcs
        yield i, js

def emit_skeletons(pdf_path: str, skeleton_dir: str) -> Dict[str, Any]:
    """
    Step 1: write per-sheet skeletons + cross-sheet index.
    """
    pdfp = Path(pdf_path)
    out_dir = Path(skeleton_dir); out_dir.mkdir(parents=True, exist_ok=True)
    libs = _try_pdf_libs()

    created = []
    page_count = 0
    if libs["fitz"] is not None:
        for i, js in _fitz_iter_pages(libs["fitz"], pdfp):
            page_count += 1
            fp = out_dir / f"sheet_{i+1:03d}.json"
            fp.write_text(json.dumps(js, indent=2), encoding="utf-8")
            created.append(fp.as_posix())
    elif libs["extract_pages"] is not None:
        for i, js in _pdfminer_iter_pages(libs["extract_pages"], libs["pdfminer_layout"], pdfp):
            page_count += 1
            fp = out_dir / f"sheet_{i+1:03d}.json"
            fp.write_text(json.dumps(js, indent=2), encoding="utf-8")
            created.append(fp.as_posix())
    else:
        js = _page_json_skeleton(pdfp.name, 0, None)
        fp = out_dir / "sheet_001.json"
        fp.write_text(json.dumps(js, indent=2), encoding="utf-8")
        created.append(fp.as_posix())
        page_count = 1

    index = {
        "sheets": [{"id": None, "title": None, "index": i+1, "views": []} for i in range(page_count)],
        "links": [],
        "globals": []
    }
    (out_dir / "cross_sheet_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    return {"page_count": page_count, "created": created, "index": (out_dir / "cross_sheet_index.json").as_posix()}


# =============================
# Files & rendering (used by OCR/Vision path)
# =============================
def ensure_dirs(cfg: Dict[str, Any]):
    for key in ["input_dir", "output_dir", "work_dir"]:
        Path(cfg[key]).mkdir(parents=True, exist_ok=True)

def maybe_disable_pil_bomb_check(cfg: Dict[str, Any]):
    if bool(cfg.get("disable_pil_bomb_check", False)):
        Image.MAX_IMAGE_PIXELS = None

def pdf_to_images(pdf_path: str, work_dir: str, dpi: int = 300, cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Convert PDF pages to images.
    Uses poppler_path from config if available.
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
        img.save(out)
        image_paths.append(str(out))
    return image_paths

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
    for page in result:
        for line in page:
            lines.append(line[1][0])
    return "\n".join(lines)

def detect_dimensions(text: str) -> List[str]:
    return sorted(set(m.group(1) for m in DIMENSION_RE.finditer(text)))

def detect_leaders(text: str) -> List[str]:
    return sorted({tok for tok in LEADER_TOKENS if tok in text})


# =============================
# Text Extraction Path (Direct PDF processing)
# =============================
def _process_single_page_text(page_data: Dict[str, Any]) -> Dict[str, Any]:
    """Helper function to process a single page with text-based VLM call."""
    page_num = page_data['page_num']
    full_text = page_data['full_text']
    vector_elements = page_data.get('vector_elements')
    pdf_path = page_data['pdf_path']
    cfg = page_data['cfg']
    schema = page_data['schema']
    
    try:
        print(f"  Processing page {page_num + 1} (text extraction)...")
        
        # Create PageBundle for text processing
        page_bundle = PageBundle(
            page_no=page_num + 1,
            sheet_hint=None,
            ocr_text=full_text,
            leaders=detect_leaders(full_text),
            dimensions=detect_dimensions(full_text),
            tables=_extract_tables_from_text(full_text),
            element_tag=f"page_{page_num+1}_direct_text"
        )
        
        # Call LLM with text-based processing
        data = call_llm_text(schema, [page_bundle], cfg.get('text_model', 'gpt-5'), cfg)
        
        # Enhance with vector data if available
        if vector_elements:
            data.setdefault('primitives', {}).update(vector_elements)
        
        # Save JSON
        out_path = Path(cfg['output_dir']) / f"{Path(pdf_path).stem}_page_{page_num + 1}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"    Saved: {out_path}")
        
        return {"success": True, "page_num": page_num, "out_path": str(out_path)}
    except Exception as e:
        print(f"    Error processing page {page_num + 1}: {e}")
        return {"success": False, "page_num": page_num, "error": str(e)}


def process_pdf_text_path(pdf_path: str, cfg: Dict[str, Any], schema: Dict[str, Any], 
                         selected_pages: Optional[set] = None) -> List[str]:
    """Process PDF using direct text extraction with parallelized VLM calls."""
    
    libs = _try_pdf_libs()
    if not libs["fitz"]:
        raise RuntimeError("PyMuPDF required for text extraction path")
    
    work_bucket = Path(cfg['work_dir']) / Path(pdf_path).stem
    work_bucket.mkdir(parents=True, exist_ok=True)
    
    output_files = []
    max_workers = int(cfg.get('max_vlm_workers', 5))
    
    try:
        doc = libs["fitz"].open(pdf_path)
        
        # Step 1: Prepare all pages (extract text, create bundles)
        page_tasks = []
        for page_num in range(doc.page_count):
            if selected_pages and (page_num + 1) not in selected_pages:
                continue
            
            print(f"  Preparing page {page_num + 1}/{doc.page_count}...")
            page = doc.load_page(page_num)
            
            # Extract text and vector data before parallelizing
            full_text = page.get_text()
            vector_elements = None
            try:
                vector_elements = _extract_vector_elements(page)
            except Exception as e:
                print(f"    Warning: Vector extraction failed for page {page_num + 1}: {e}")
            
            # Store task data for parallel processing
            page_tasks.append({
                'page_num': page_num,
                'full_text': full_text,
                'vector_elements': vector_elements,
                'pdf_path': pdf_path,
                'cfg': cfg,
                'schema': schema
            })
        
        # Step 2: Parallelize VLM calls
        print(f"  Processing {len(page_tasks)} pages with {max_workers} parallel workers...")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_process_single_page_text, task): task for task in page_tasks}
            
            for future in as_completed(futures):
                result = future.result()
                if result.get("success"):
                    output_files.append(result.get("out_path"))
                else:
                    print(f"  Warning: Page {result.get('page_num') + 1} failed: {result.get('error')}")
        
        doc.close()
        
    except Exception as e:
        print(f"  Text extraction failed: {e}")
        print(f"  Falling back to vision processing...")
        raise
    
    return output_files

def _extract_tables_from_text(text: str) -> List[str]:
    """Extract potential table content from text."""
    lines = text.split('\n')
    tables = []
    current_table = []
    for line in lines:
        line = line.strip()
        if not line:
            if current_table and len(current_table) > 2:
                tables.append('\n'.join(current_table))
            current_table = []
            continue
        numbers = len(re.findall(r'\d+[\'\"]*\-*\d*[\'\"]*|\d+\.?\d*\s*(?:mm|cm|m|ft|in)', line))
        spaces = len(re.findall(r'\s{3,}', line))
        if numbers >= 2 or spaces >= 2:
            current_table.append(line)
        else:
            if current_table and len(current_table) > 2:
                tables.append('\n'.join(current_table))
            current_table = []
    if current_table and len(current_table) > 2:
        tables.append('\n'.join(current_table))
    return tables

def _extract_vector_elements(page) -> Dict[str, List]:
    """Extract vector elements (lines, shapes) from PDF page."""
    elements = {"lines": [], "arcs": [], "symbols": []}
    try:
        drawings = page.get_drawings()
        for drawing in drawings:
            for item in drawing.get("items", []):
                if item[0] == "l":
                    elements["lines"].append({
                        "id": f"L{len(elements['lines'])+1}",
                        "p1": [float(item[1].x), float(item[1].y)],
                        "p2": [float(item[2].x), float(item[2].y)]
                    })
                elif item[0] in ["c", "re"]:
                    bbox = drawing.get("rect", [0, 0, 0, 0])
                    elements["arcs"].append({
                        "id": f"A{len(elements['arcs'])+1}",
                        "kind": "curve" if item[0] == "c" else "rectangle",
                        "bbox": [float(x) for x in bbox]
                    })
    except Exception:
        pass
    return elements


# =============================
# Whitespace segmentation (annotation-aware)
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
# LLM calls (Structured Outputs)
# =============================
def get_openai_client(cfg: Dict[str, Any]) -> OpenAI:
    """
    Get an OpenAI client using API key from either environment or config.yaml.
    Config takes priority if present.
    """
    api_key = cfg.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("No OpenAI API key found. Please set it in config.yaml (openai_api_key) or export OPENAI_API_KEY.")
    return OpenAI(api_key=api_key)


def call_llm_text(schema: Dict[str, Any], pages: List[PageBundle], model: str,
                  cfg: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    client = get_openai_client(cfg)

    payload = {"pages": [p.__dict__ for p in pages]}
    
    instructions = (
        "You are a structural-drawing interpreter. Output only JSON that matches the provided schema.\n"
        "Extract: title block, general notes, plans, sections/details, dimensions, rebar callouts, "
        "and design tables. Use numeric units as shown. Unknown/illegible -> null. "
        "Return JSON only—no prose."
    )
    
    if context:
        instructions += "\n\nDOCUMENT CONTEXT:\n"
        if context.get('document_context'):
            doc_ctx = context['document_context']
            if doc_ctx.get('building_loads'):
                instructions += f"Building loads from other sheets: {json.dumps(doc_ctx['building_loads'], indent=2)}\n"
            if doc_ctx.get('material_properties'):
                instructions += f"Material properties: {json.dumps(doc_ctx['material_properties'], indent=2)}\n"
            if doc_ctx.get('design_criteria'):
                instructions += f"Design criteria: {json.dumps(doc_ctx['design_criteria'], indent=2)}\n"
        if context.get('sheet_relationships'):
            rel = context['sheet_relationships']
            if rel.get('references_to'):
                instructions += f"This sheet references: {', '.join(rel['references_to'])}\n"
            if rel.get('referenced_by'):
                instructions += f"Referenced by sheets: {', '.join(rel['referenced_by'])}\n"
            if rel.get('related_sheets'):
                instructions += f"Related sheets: {', '.join(rel['related_sheets'])}\n"
        instructions += "Use this context to improve extraction accuracy and maintain consistency across sheets.\n"
        payload["context"] = context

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

def call_llm_vision(schema: Dict[str, Any], image_paths: List[str], model: str,
                    cfg: Dict[str, Any]) -> Dict[str, Any]:
    client = get_openai_client(cfg)

    instructions = (
        "You are a structural-drawing interpreter. Output only JSON that matches the provided schema.\n"
        "From images, extract title block, general notes, plans, sections/details, scales/dimensions, "
        "rebar sizes/spacings, covers, footing/stem dims, and drainage notes. Unknown -> null. "
        "Return JSON only."
    )

    user_content: List[Dict[str, Any]] = [
        {"type": "text", "text": instructions},
        {"type": "text", "text": "Schema will be enforced via response_format; proceed with extraction."}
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


# =============================
# Main processing (OCR/Vision pipeline)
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
        
        if cfg.get("force_vision_mode", False):
            use_text_path = False
            print(f"  → Using vision path (forced by config)")
        else:
            use_text_path = quality_metrics["use_text_path"]
            if use_text_path:
                print(f"  ✓ Using text extraction path ({quality_metrics['text_coverage']:.1%} coverage)")
            else:
                print(f"  → Using vision path ({quality_metrics['reason']})")
                
    elif processing_mode == "text_only":
        use_text_path = True
        print(f"  ✓ Using text extraction path (forced by config)")
    elif processing_mode == "vision_only":
        use_text_path = False
        print(f"  → Using vision path (forced by config)")
    else:
        use_text_path = False
        print(f"  → Using legacy vision mode")
    
    if use_text_path:
        try:
            process_pdf_text_path(pdf_path, cfg, schema, selected_pages)
            return
        except Exception as e:
            print(f"  Text extraction failed: {e}")
            print(f"  Falling back to vision processing...")
    
    process_pdf_vision_path(pdf_path, cfg, schema, selected_pages)


def _process_single_page_vision(page_data: Dict[str, Any]) -> Dict[str, Any]:
    """Helper function to process a single page with VLM call."""
    page_idx = page_data['page_idx']
    page_img = page_data['page_img']
    element_images = page_data['element_images']
    pdf_path = page_data['pdf_path']
    cfg = page_data['cfg']
    schema = page_data['schema']
    vision_mode = page_data['vision_mode']
    backend = page_data['backend']
    
    try:
        print(f"  Processing page {page_idx} (vision/OCR)...")
        
        # ----- OCR or Vision call -----
        if not vision_mode:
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
            data = call_llm_text(schema, page_bundles, cfg.get('text_model', 'gpt-5'), cfg)
        else:
            data = call_llm_vision(schema, element_images, cfg.get('vision_model', 'gpt-5'), cfg)

        # ----- save JSON per page -----
        out_path = Path(cfg['output_dir']) / f"{Path(pdf_path).stem}_page_{page_idx}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"    Saved: {out_path}")
        
        return {"success": True, "page_idx": page_idx, "out_path": str(out_path)}
    except Exception as e:
        print(f"    Error processing page {page_idx}: {e}")
        return {"success": False, "page_idx": page_idx, "error": str(e)}


def process_pdf_vision_path(pdf_path: str, cfg: Dict[str, Any], schema: Dict[str, Any], selected_pages: Optional[set] = None):
    """Process PDF using vision/OCR path with parallelized VLM calls."""
    work_bucket = Path(cfg['work_dir']) / Path(pdf_path).stem
    work_bucket.mkdir(parents=True, exist_ok=True)

    page_dpi = int(cfg.get("dpi_page", 300))
    images = pdf_to_images(pdf_path, str(work_bucket), dpi=page_dpi, cfg=cfg)

    split_mode = cfg.get("split_mode", "whitespace")
    backend = cfg.get('ocr_backend', 'tesseract')
    vision_mode = bool(cfg.get('vision_mode', False))
    max_workers = int(cfg.get('max_vlm_workers', 5))

    # Step 1: Prepare all pages (image processing, cropping, OCR prep)
    page_tasks = []
    for page_idx, page_img in enumerate(images, start=1):
        if selected_pages and page_idx not in selected_pages:
            continue

        print(f"  Preparing page {page_idx}/{len(images)}...")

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

        # Store task data for parallel processing
        page_tasks.append({
            'page_idx': page_idx,
            'page_img': page_img,
            'element_images': element_images,
            'pdf_path': pdf_path,
            'cfg': cfg,
            'schema': schema,
            'vision_mode': vision_mode,
            'backend': backend
        })

    # Step 2: Parallelize VLM calls
    print(f"  Processing {len(page_tasks)} pages with {max_workers} parallel workers...")
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_single_page_vision, task): task for task in page_tasks}
        
        for future in as_completed(futures):
            result = future.result()
            if not result.get("success"):
                print(f"  Warning: Page {result.get('page_idx')} failed: {result.get('error')}")


def main(cfg: Dict[str, Any], selected_pages: Optional[set] = None, pdf_override: Optional[str] = None):
    # load schema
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
        print(f"No PDFs found in {cfg['input_dir']} (looked for *.pdf)")
        return

    for pdf in to_process:
        print(f"Processing {pdf}...")
        process_pdf(pdf, cfg, schema, selected_pages)


# =============================
# CLI
# =============================
if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--pdf", help="Path to a single PDF to process", default=None)
    parser.add_argument("--pages", help="Comma-separated pages/ranges (e.g., 1,3,5-7)", default=None)

    # Step-1 skeleton flags
    parser.add_argument("--emit-skeletons", action="store_true",
                        help="Write per-sheet skeleton JSONs + cross-sheet index")
    parser.add_argument("--skeleton-dir", default=None,
                        help="Directory for skeleton outputs (default: <output_dir>/skeleton)")

    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Parse --pages into a set of ints
    selected_pages = None
    if args.pages:
        selected_pages = set()
        for part in args.pages.split(","):
            part = part.strip()
            if "-" in part:
                start, end = map(int, part.split("-"))
                selected_pages.update(range(start, end + 1))
            else:
                selected_pages.add(int(part))

    # Emit skeletons first (optional)
    if args.emit_skeletons:
        skel_dir = args.skeleton_dir or str(Path(cfg["output_dir"]) / "skeleton")
        pdfs = [args.pdf] if args.pdf else [str(p) for p in Path(cfg["input_dir"]).glob("*.pdf")]
        if not pdfs:
            print(f"No PDFs found in {cfg['input_dir']} (looked for *.pdf)")
        else:
            for pdf_path in pdfs:
                print(f"[skeleton] {pdf_path}")
                summary = emit_skeletons(pdf_path, skel_dir)
                print(f"  pages: {summary['page_count']}")
                print(f"  index: {summary['index']}")

    # Run your OCR/Vision pipeline
    main(cfg, selected_pages=selected_pages, pdf_override=args.pdf)
