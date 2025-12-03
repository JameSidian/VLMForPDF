#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDF Screenshot and Cropping Tool

Standalone script that:
1. Takes screenshots of PDF pages (converts to images)
2. Crops elements from pages using whitespace detection

Usage:
    python pdf_screenshot_tool.py <pdf_path> [--output-dir OUTPUT_DIR] [--dpi DPI] [--page PAGE]
"""

import os
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import cv2
from pdf2image import convert_from_path
from PIL import Image

# Try to import yaml for config file support
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


# =============================
# Config File Loading
# =============================
def load_poppler_path_from_config(config_path: Optional[str] = None) -> Optional[str]:
    """
    Try to load poppler_path from config file, similar to extract_drawings_enhanced.py
    Checks common config file locations.
    """
    if not YAML_AVAILABLE:
        return None
    
    # Common config file names to check
    config_files = []
    if config_path:
        config_files.append(Path(config_path))
    else:
        # Check in current directory and parent directory
        for base_dir in [Path.cwd(), Path.cwd().parent]:
            config_files.extend([
                base_dir / "config_structural_analysis.yaml",
                base_dir / "config_enhanced.yaml",
                base_dir / "config.yaml",
            ])
    
    for config_file in config_files:
        if config_file.exists():
            try:
                with open(config_file) as f:
                    cfg = yaml.safe_load(f)
                    poppler_path = cfg.get("poppler_path")
                    if poppler_path and os.path.exists(poppler_path):
                        print(f"  Found Poppler path in config: {config_file}")
                        return poppler_path
            except Exception as e:
                continue
    
    return None


def find_poppler_path() -> Optional[str]:
    """
    Try to find Poppler path from:
    1. Config file (like extract_drawings_enhanced.py)
    2. Common installation locations
    3. Environment variable
    """
    # Try config file first
    poppler_path = load_poppler_path_from_config()
    if poppler_path:
        return poppler_path
    
    # Try common Windows installation paths
    common_paths = [
        r"C:\poppler-25.11.0\Library\bin",
        r"C:\poppler\Library\bin",
        r"C:\Program Files\poppler\Library\bin",
        os.path.expanduser(r"~\poppler\Library\bin"),
    ]
    
    for path in common_paths:
        if os.path.exists(path):
            print(f"  Found Poppler at common location: {path}")
            return path
    
    # Try environment variable
    env_path = os.getenv("POPPLER_PATH")
    if env_path and os.path.exists(env_path):
        print(f"  Found Poppler from environment: {env_path}")
        return env_path
    
    return None


# =============================
# PDF to Images (Screenshot Function)
# =============================
def pdf_to_images(pdf_path: str, work_dir: str, dpi: int = 150, poppler_path: Optional[str] = None, 
                  compress_level: int = 6) -> List[str]:
    """
    Convert PDF pages to images with optimized quality/size settings.
    Uses 150 DPI default (optimal for VLM extraction with good file size).
    PNG format only (lossless, required for technical drawings).
    
    Args:
        pdf_path: Path to PDF file
        work_dir: Directory to save images
        dpi: Resolution for conversion (default: 150)
        poppler_path: Optional path to Poppler bin directory (if None, will try to auto-detect)
        compress_level: PNG compression level 0-9 (default: 6, good balance)
    
    Returns:
        List of paths to saved image files
    """
    # Auto-detect poppler if not provided
    if not poppler_path:
        poppler_path = find_poppler_path()
    
    if poppler_path:
        # Check if path exists
        if not os.path.exists(poppler_path):
            raise FileNotFoundError(
                f"Poppler path not found: {poppler_path}\n"
                f"Please install Poppler from: https://github.com/oschwartz10612/poppler-windows/releases\n"
                f"Then specify the path to the 'bin' folder.\n"
                f"Example: --poppler-path \"C:\\path\\to\\poppler\\Library\\bin\""
            )
        print(f"  Using Poppler path: {poppler_path}")
        pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
    else:
        print("  Warning: No poppler_path specified. Trying system PATH...")
        print("  (If this fails, use --poppler-path or add poppler_path to a config file)")
        pages = convert_from_path(pdf_path, dpi=dpi)
    
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    image_paths = []
    
    for i, img in enumerate(pages):
        out = Path(work_dir) / f"{Path(pdf_path).stem}_p{i+1:03d}.png"
        
        # Save as PNG with compression (lossless format required for technical drawings)
        img.save(out, format='PNG', compress_level=compress_level, optimize=True)
        
        file_size_mb = os.path.getsize(out) / (1024 * 1024)
        image_paths.append(str(out))
        print(f"    Saved: {out} ({file_size_mb:.2f} MB)")
    
    return image_paths


# =============================
# Whitespace Segmentation Helpers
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


# =============================
# Cropping Function
# =============================
def crop_elements_by_whitespace(img_path: str, out_dir: str, cfg: Dict[str, Any] = None, 
                                pdf_path: Optional[str] = None, page_num: Optional[int] = None) -> List[str]:
    """
    Segment drawing into elements using whitespace detection.
    
    If pdf_path and page_num are provided, crops directly from PDF for maximum quality.
    Otherwise, uses the pre-saved image (lower quality due to double save).
    
    Args:
        img_path: Path to the page image
        out_dir: Directory to save cropped images
        cfg: Configuration dictionary with cropping parameters
        pdf_path: Optional path to PDF for direct cropping
        page_num: Optional page number (0-indexed) for direct PDF cropping
    
    Returns:
        List of paths to cropped image files
    """
    if cfg is None:
        cfg = {}
    
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    # Option 1: Crop directly from PDF (best quality, no double save)
    if pdf_path and page_num is not None and cfg.get("crop_from_pdf", True):
        try:
            print(f"    Using PDF cropping path (direct from PDF at {cfg.get('crop_dpi', 200)} DPI)")
            import fitz  # PyMuPDF
            doc = fitz.open(pdf_path)
            page = doc.load_page(page_num)
            
            # First, detect regions using the saved image (for whitespace detection)
            img = cv2.imread(img_path)
            if img is None:
                raise ValueError(f"Could not read image: {img_path}")
            h, w = img.shape[:2]
            
            bin_img = _binarize_for_whitespace(img)
            bin_img = _ignore_bands(bin_img, cfg)
            ink = (bin_img < 250).astype(np.uint8) * 255
            
            # Debug: Check how much of the image is classified as "ink"
            ink_percentage = (np.sum(ink > 0) / (w * h)) * 100
            print(f"    Ink coverage: {ink_percentage:.1f}% of image")
            
            # Save debug images if requested
            if cfg.get("ws_debug_overlays", False):
                debug_dir = Path(out_dir).parent
                cv2.imwrite(str(debug_dir / f"{Path(img_path).stem}_binarized.png"), bin_img)
                cv2.imwrite(str(debug_dir / f"{Path(img_path).stem}_ink.png"), ink)
                print(f"    Debug images saved: binarized and ink masks")
            
            # Use smaller dilation to connect elements within details
            # But not so large that it connects across whitespace gaps
            image_dpi = int(cfg.get("image_dpi", 150))
            dpi_scale = image_dpi / 400.0
            
            # Smaller kernel - only connect very close elements (within a detail)
            # Half the normal size to preserve whitespace gaps between details
            k1 = max(3, int(cfg.get("ws_morph_kernel_px", 11) * dpi_scale * 0.5))
            it1 = int(cfg.get("ws_morph_iter", 1))
            kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (k1, k1))
            glued = cv2.dilate(ink, kernel1, iterations=it1)
            
            # Skip second dilation - we want to preserve whitespace gaps between details
            # The grow_to_whitespace function will handle expanding regions to boundaries
            
            contours, _ = cv2.findContours(glued, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Calculate adaptive minimum area based on image size (for 150 DPI)
            # At 150 DPI, images are smaller, so we scale the threshold
            # Default 180000 was for ~400 DPI, so for 150 DPI we need ~1/7th
            image_dpi = int(cfg.get("image_dpi", 150))
            base_min_area = int(cfg.get("ws_min_area_px", 180000))
            # Scale based on DPI ratio: (150/400)^2 ≈ 0.14
            dpi_ratio = (image_dpi / 400.0) ** 2
            scaled_area = int(base_min_area * dpi_ratio)
            # Use 0.05% of image area as minimum (much lower threshold)
            min_area = max(scaled_area, int(w * h * 0.0005), 5000)  # At least 5,000 pixels or 0.05% of image
            
            print(f"    Image size: {w}x{h} pixels, DPI: {image_dpi}, Min area threshold: {min_area}")
            
            boxes = []
            max_area_found = 0
            total_contours = len(contours)
            for c in contours:
                x, y, ww, hh = cv2.boundingRect(c)
                area = ww * hh
                max_area_found = max(max_area_found, area)
                if area < min_area:
                    continue
                if ww > 0.96*w and hh > 0.96*h:
                    continue
                boxes.append((x, y, ww, hh))
            
            print(f"    Found {total_contours} contours, largest area: {max_area_found} pixels, regions after filtering: {len(boxes)}")
            
            if not boxes:
                doc.close()
                print("    No regions found for cropping")
                return []
            
            boxes = _merge_overlaps(boxes, iou_threshold=float(cfg.get("ws_iou_merge", 0.22)))
            
            # Scale whitespace and padding parameters for 150 DPI
            image_dpi = int(cfg.get("image_dpi", 150))
            dpi_scale = image_dpi / 400.0
            min_ws = max(int(cfg.get("ws_min_whitespace_px", 60) * dpi_scale), 20)  # Min 20px
            pad = max(int(cfg.get("ws_pad_px", 80) * dpi_scale), 30)  # Min 30px
            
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
            # We need to account for the DPI used to create the image
            pdf_rect = page.rect
            pdf_w, pdf_h = pdf_rect.width, pdf_rect.height
            
            # Get the DPI that was used to create the image (from config or default)
            # We need to know this to properly scale coordinates
            image_dpi = int(cfg.get("image_dpi", 150))
            
            # Calculate scale factors: PDF coordinates per pixel
            # The image was created at image_dpi, so we scale accordingly
            scale_x = pdf_w / w
            scale_y = pdf_h / h
            
            # Crop directly from PDF at high DPI
            crop_dpi = int(cfg.get("crop_dpi", 200))  # Use 200 DPI for crops (matches config_structural_analysis.yaml)
            crops = []
            for i, (x, y, ww, hh) in enumerate(grown, start=1):
                # Convert pixel coordinates to PDF coordinates
                pdf_x = x * scale_x
                pdf_y = y * scale_y
                pdf_w_box = ww * scale_x
                pdf_h_box = hh * scale_y
                
                # Ensure coordinates are within page bounds
                pdf_x = max(0, min(pdf_x, pdf_w))
                pdf_y = max(0, min(pdf_y, pdf_h))
                pdf_w_box = min(pdf_w_box, pdf_w - pdf_x)
                pdf_h_box = min(pdf_h_box, pdf_h - pdf_y)
                
                # Create rectangle in PDF coordinates
                rect = fitz.Rect(pdf_x, pdf_y, pdf_x + pdf_w_box, pdf_y + pdf_h_box)
                
                # Get pixmap directly from PDF at high DPI
                pix = page.get_pixmap(clip=rect, dpi=crop_dpi)
                
                out = Path(out_dir) / f"{Path(img_path).stem}_ws{i:02d}.png"
                # Save directly from PDF (single save, maximum quality)
                # Use compression level 6 to match screenshot settings
                pix.save(str(out))
                crops.append(str(out))
                file_size_mb = os.path.getsize(out) / (1024 * 1024)
                print(f"    Cropped: {out} ({file_size_mb:.2f} MB)")
            
            # Debug overlay
            if cfg.get("ws_debug_overlays", False):
                overlay = img.copy()
                for (x, y, ww, hh) in grown:
                    cv2.rectangle(overlay, (x, y), (x+ww, y+hh), (40, 200, 40), 6)
                overlay_path = Path(out_dir) / f"{Path(img_path).stem}_ws_overlay.png"
                # Use compression level 6 to match screenshot settings
                overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                overlay_pil = Image.fromarray(overlay_rgb)
                compress_level = int(cfg.get("compress_level", 6))
                overlay_pil.save(str(overlay_path), format='PNG', compress_level=compress_level, optimize=True)
                print(f"    Debug overlay: {overlay_path}")
            
            doc.close()
            return crops
            
        except Exception as e:
            print(f"    Warning: Direct PDF cropping failed ({e}), falling back to image cropping")
            # Fall through to image-based cropping
    
    # Option 2: Crop from saved image (fallback, lower quality)
    print(f"    Using screenshot cropping path (from saved image at {cfg.get('image_dpi', 150)} DPI)")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Could not read image: {img_path}")
    h, w = img.shape[:2]

    bin_img = _binarize_for_whitespace(img)
    bin_img = _ignore_bands(bin_img, cfg)

    ink = (bin_img < 250).astype(np.uint8) * 255

    # Debug: Check how much of the image is classified as "ink"
    ink_percentage = (np.sum(ink > 0) / (w * h)) * 100
    print(f"    Ink coverage: {ink_percentage:.1f}% of image")
    
    # Save debug images if requested
    if cfg.get("ws_debug_overlays", False):
        debug_dir = Path(out_dir).parent
        cv2.imwrite(str(debug_dir / f"{Path(img_path).stem}_binarized.png"), bin_img)
        cv2.imwrite(str(debug_dir / f"{Path(img_path).stem}_ink.png"), ink)
        print(f"    Debug images saved: binarized and ink masks")

    # Use smaller dilation to connect elements within details
    # But not so large that it connects across whitespace gaps
    image_dpi = int(cfg.get("image_dpi", 150))
    dpi_scale = image_dpi / 400.0
    
    # Smaller kernel - only connect very close elements (within a detail)
    # Half the normal size to preserve whitespace gaps between details
    k1 = max(3, int(cfg.get("ws_morph_kernel_px", 11) * dpi_scale * 0.5))
    it1 = int(cfg.get("ws_morph_iter", 1))
    kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (k1, k1))
    glued = cv2.dilate(ink, kernel1, iterations=it1)
    
    # Skip second dilation - we want to preserve whitespace gaps between details
    # The grow_to_whitespace function will handle expanding regions to boundaries
    
    contours, _ = cv2.findContours(glued, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Calculate adaptive minimum area based on image size (for 150 DPI)
    # At 150 DPI, images are smaller, so we scale the threshold
    image_dpi = int(cfg.get("image_dpi", 150))
    base_min_area = int(cfg.get("ws_min_area_px", 180000))
    # Scale based on DPI ratio: (150/400)^2 ≈ 0.14
    dpi_ratio = (image_dpi / 400.0) ** 2
    scaled_area = int(base_min_area * dpi_ratio)
    # Use 0.05% of image area as minimum
    min_area = max(scaled_area, int(w * h * 0.0005), 5000)  # At least 5,000 pixels or 0.05% of image
    
    print(f"    Image size: {w}x{h} pixels, DPI: {image_dpi}, Min area threshold: {min_area}")
    
    boxes = []
    max_area_found = 0
    total_contours = len(contours)
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        max_area_found = max(max_area_found, area)
        if area < min_area:
            continue
        if ww > 0.96*w and hh > 0.96*h:
            continue
        boxes.append((x, y, ww, hh))

    print(f"    Found {total_contours} contours, largest area: {max_area_found} pixels, regions after filtering: {len(boxes)}")

    if not boxes:
        print("    No regions found for cropping")
        return []

    boxes = _merge_overlaps(boxes, iou_threshold=float(cfg.get("ws_iou_merge", 0.22)))

    # Scale whitespace and padding parameters for 150 DPI
    image_dpi = int(cfg.get("image_dpi", 150))
    dpi_scale = image_dpi / 400.0
    min_ws = max(int(cfg.get("ws_min_whitespace_px", 60) * dpi_scale), 20)  # Min 20px
    pad = max(int(cfg.get("ws_pad_px", 80) * dpi_scale), 30)  # Min 30px
    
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
        # Save with compression level 6 to match screenshot settings
        # Convert to PIL Image to use compress_level parameter
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb)
        compress_level = int(cfg.get("compress_level", 6))
        crop_pil.save(str(out), format='PNG', compress_level=compress_level, optimize=True)
        crops.append(str(out))
        file_size_mb = os.path.getsize(out) / (1024 * 1024)
        print(f"    Cropped: {out} ({file_size_mb:.2f} MB)")

    if cfg.get("ws_debug_overlays", False):
        overlay = img.copy()
        for (x, y, ww, hh) in grown:
            cv2.rectangle(overlay, (x, y), (x+ww, y+hh), (40, 200, 40), 6)
        overlay_path = Path(out_dir) / f"{Path(img_path).stem}_ws_overlay.png"
        # Use compression level 6 to match screenshot settings
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        overlay_pil = Image.fromarray(overlay_rgb)
        compress_level = int(cfg.get("compress_level", 6))
        overlay_pil.save(str(overlay_path), format='PNG', compress_level=compress_level, optimize=True)
        print(f"    Debug overlay: {overlay_path}")

    return crops


# =============================
# Main Function
# =============================
def main():
    parser = argparse.ArgumentParser(
        description="PDF Screenshot and Cropping Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Take screenshots of all pages (default: PNG, 150 DPI, compression level 6)
  python pdf_screenshot_tool.py input.pdf
  
  # Higher PNG compression for smaller files (slower but smaller)
  python pdf_screenshot_tool.py input.pdf --compress-level 9
  
  # Custom DPI if needed
  python pdf_screenshot_tool.py input.pdf --dpi 200
  
  # Take screenshot of specific page
  python pdf_screenshot_tool.py input.pdf --page 1
  
  # Take screenshots and crop elements
  python pdf_screenshot_tool.py input.pdf --crop
  
  # Use custom output directory
  python pdf_screenshot_tool.py input.pdf --output-dir output_images
  
  # Specify Poppler path manually (overrides config file)
  python pdf_screenshot_tool.py input.pdf --poppler-path "C:\\poppler\\Library\\bin"
        """
    )
    parser.add_argument("pdf_path", help="Path to PDF file")
    parser.add_argument("--output-dir", "-o", default="pdf_screenshots", 
                       help="Output directory for images (default: pdf_screenshots)")
    parser.add_argument("--dpi", type=int, default=150,
                       help="DPI for PDF to image conversion (default: 150, optimal for VLM)")
    parser.add_argument("--compress-level", type=int, default=6, choices=range(0, 10),
                       metavar='[0-9]',
                       help="PNG compression level 0-9 (default: 6, 0=no compression, 9=max compression)")
    parser.add_argument("--page", type=int, default=None,
                       help="Process only specific page number (1-indexed)")
    parser.add_argument("--crop", action="store_true",
                       help="Also crop elements using whitespace detection")
    parser.add_argument("--poppler-path", type=str, default=None,
                       help="Path to Poppler bin directory (overrides config file)")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to config YAML file (to read poppler_path)")
    parser.add_argument("--crop-dpi", type=int, default=200,
                       help="DPI for cropped images (default: 200, optimal for VLM extraction)")
    parser.add_argument("--debug-overlay", action="store_true",
                       help="Save debug overlay showing crop regions")
    
    args = parser.parse_args()
    
    pdf_path = Path(args.pdf_path)
    if not pdf_path.exists():
        print(f"Error: PDF file not found: {pdf_path}")
        return
    
    output_dir = Path(args.output_dir)
    screenshots_dir = output_dir / "screenshots8"
    crops_dir = output_dir / "crops8"
    
    print(f"\n{'='*60}")
    print(f"PDF Screenshot Tool")
    print(f"{'='*60}")
    print(f"PDF: {pdf_path}")
    print(f"Output directory: {output_dir}")
    print(f"DPI: {args.dpi}")
    print(f"Format: PNG (lossless, required for technical drawings)")
    print(f"PNG Compression Level: {args.compress_level}")
    if args.page:
        print(f"Processing page: {args.page}")
    print(f"{'='*60}\n")
    
    # Step 1: Take screenshots
    print("Step 1: Converting PDF pages to images...")
    try:
        # Get poppler path (command line override > config file > auto-detect)
        poppler_path = args.poppler_path
        if not poppler_path:
            poppler_path = load_poppler_path_from_config(args.config)
        
        image_paths = pdf_to_images(
            str(pdf_path), 
            str(screenshots_dir), 
            dpi=args.dpi,
            poppler_path=poppler_path,
            compress_level=args.compress_level
        )
        
        if args.page:
            # Filter to specific page
            page_idx = args.page - 1
            if page_idx < len(image_paths):
                image_paths = [image_paths[page_idx]]
            else:
                print(f"Error: Page {args.page} not found (PDF has {len(image_paths)} pages)")
                return
        
        print(f"\n✓ Screenshots saved to: {screenshots_dir}")
        print(f"  Total images: {len(image_paths)}")
        
        # Step 2: Crop if requested
        if args.crop:
            print(f"\nStep 2: Cropping elements from images...")
            crop_config = {
                "crop_from_pdf": True,  # Use PDF cropping path
                "crop_dpi": args.crop_dpi,
                "image_dpi": args.dpi,  # Pass the DPI used for screenshots
                "compress_level": args.compress_level,  # Pass compression level
                "ws_debug_overlays": args.debug_overlay,
                "ws_min_area_px": 180000,
                "ws_max_elements_per_page": 20,
            }
            
            all_crops = []
            for img_path in image_paths:
                print(f"\n  Processing: {Path(img_path).name}")
                crops = crop_elements_by_whitespace(
                    img_path,
                    str(crops_dir / Path(img_path).stem),
                    cfg=crop_config,
                    pdf_path=str(pdf_path),
                    page_num=image_paths.index(img_path) if not args.page else args.page - 1
                )
                all_crops.extend(crops)
            
            print(f"\n✓ Crops saved to: {crops_dir}")
            print(f"  Total crops: {len(all_crops)}")
        
        print(f"\n{'='*60}")
        print(f"✓ Processing complete!")
        print(f"{'='*60}")
        print(f"\nOutput locations:")
        print(f"  Screenshots: {screenshots_dir.absolute()}")
        if args.crop:
            print(f"  Crops: {crops_dir.absolute()}")
        print()
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

