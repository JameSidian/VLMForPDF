"""
Simple PDF to VLM with Bounding Box Detection
Similar to screenshot processing but with automatic region detection and cropping.

Just update HARDCODED_PDF below with your file path and run:
    python simple_pdf_vlm.py
"""

import base64
import json
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from openai import OpenAI
from pdf2image import convert_from_path
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

# Hardcoded settings - just change the file path here
HARDCODED_PDF = "in/2021-0554-10_165 Courtland.pdf"
POPPLER_PATH = "C:\\poppler-25.11.0\\Library\\bin"
DPI = 150
OUTPUT_DIR = "out_simple"  # Different folder for comparison
WORK_DIR = "work_simple"   # Different work folder

def encode_image_to_base64(image_path: str) -> str:
    """Read image file and encode to base64"""
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    if len(image_data) == 0:
        raise ValueError(f"Image file is empty: {image_path}")
    
    b64 = base64.b64encode(image_data).decode("utf-8")
    
    if not b64 or len(b64) < 100:
        raise ValueError(f"Base64 encoding failed for: {image_path}")
    
    return b64

def get_image_mime_type(image_path: str) -> str:
    """Determine MIME type from file extension"""
    ext = Path(image_path).suffix.lower()
    return "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"

def describe_image_for_search(image_base64: str, user_question: str = "", mime_type: str = "image/png") -> str:
    """Use VLM to convert an image into a searchable text description - same as your frontend"""
    client = OpenAI()
    
    # Simplified, more direct prompt
    if user_question:
        prompt = f"""Analyze this technical drawing image and provide a detailed description. The user is asking: "{user_question}"

Describe everything you see in the image including:
- Document type, titles, project numbers, dates, company names
- All visible text (headers, notes, dimensions, measurements, reference numbers, tables)
- Technical content (structural members, materials, connections, specifications, code references)
- Graphical elements (drawings, diagrams, scales, symbols, patterns)
- Key terms for search and retrieval

Be thorough and describe all visible details."""
    else:
        prompt = """Analyze this technical drawing image and provide a detailed description.

Describe everything you see in the image including:
- Document type, titles, project numbers, dates, company names
- All visible text (headers, notes, dimensions, measurements, reference numbers, tables)
- Technical content (structural members, materials, connections, specifications, code references)
- Graphical elements (drawings, diagrams, scales, symbols, patterns)
- Key terms for search and retrieval

Be thorough and describe all visible details."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",  # Use gpt-4o instead of mini for better vision reliability
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_base64}",
                            "detail": "high"
                        }
                    }
                ]
            }],
            max_tokens=2000
        )
        
        content = response.choices[0].message.content
        
        # Check for generic responses that indicate image wasn't processed
        if content and ("I can't analyze" in content or "I can't see" in content or 
                        "guide you through" in content.lower() or "I don't have access" in content.lower()):
            print(f"  ⚠️  Warning: Model may not have received image - got generic response")
            raise ValueError("Model returned generic response - image may not have been processed")
        
        return content
        
    except Exception as e:
        print(f"  ❌ API Error: {e}")
        raise

def detect_regions_with_bboxes(img_path: str, min_area: int = 50000, max_regions: int = 10):
    """
    Detect regions in image using whitespace detection (simplified version).
    Returns list of (x, y, width, height) bounding boxes.
    """
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    # Convert to grayscale and binarize
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
    
    # Morphological operations to connect nearby elements
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dilated = cv2.dilate(binary, kernel, iterations=2)
    
    # Find contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Get bounding boxes
    boxes = []
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        
        # Filter by area and size
        if area < min_area:
            continue
        if ww > 0.95 * w or hh > 0.95 * h:  # Skip if too large (probably full page)
            continue
        
        boxes.append((x, y, ww, hh))
    
    # Sort by position (top to bottom, left to right)
    boxes = sorted(boxes, key=lambda b: (b[1] // 200, b[0]))
    
    # Limit number of regions
    if len(boxes) > max_regions:
        boxes = boxes[:max_regions]
    
    return boxes

def crop_regions(img_path: str, boxes: list, output_dir: str) -> list:
    """Crop regions from image based on bounding boxes"""
    img = Image.open(img_path)
    crops = []
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    base_name = Path(img_path).stem
    
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        # Add padding
        pad = 20
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(img.width - x, w + 2 * pad)
        h = min(img.height - y, h + 2 * pad)
        
        crop = img.crop((x, y, x + w, y + h))
        out_path = Path(output_dir) / f"{base_name}_crop_{i:02d}.jpg"
        crop.save(out_path, format='JPEG', quality=90, optimize=True)
        crops.append({
            "path": str(out_path),
            "bbox": [x, y, w, h]
        })
    
    return crops

def pdf_to_images(pdf_path: str, work_dir: str, dpi: int = 150) -> list:
    """Convert PDF pages to images"""
    print(f"Converting PDF to images at {dpi} DPI...")
    
    import os
    if not os.path.exists(POPPLER_PATH):
        raise FileNotFoundError(f"Poppler not found at: {POPPLER_PATH}")
    
    pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=POPPLER_PATH)
    image_paths = []
    
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    pdf_name = Path(pdf_path).stem
    
    for i, img in enumerate(pages, start=1):
        out_path = Path(work_dir) / f"{pdf_name}_page_{i:03d}.jpg"
        img.save(out_path, format='JPEG', quality=90, optimize=True)
        image_paths.append(str(out_path))
        print(f"  Saved page {i}: {out_path}")
    
    return image_paths

def process_pdf(pdf_path: str, user_question: str = ""):
    """Process PDF: convert to images, detect regions, get VLM descriptions"""
    pdf_name = Path(pdf_path).stem
    
    print("=" * 60)
    print(f"PDF: {pdf_path}")
    if user_question:
        print(f"Question: {user_question}")
    print("=" * 60)
    
    # Convert PDF to images
    work_dir = Path(WORK_DIR) / pdf_name
    work_dir.mkdir(parents=True, exist_ok=True)
    
    image_paths = pdf_to_images(pdf_path, str(work_dir), dpi=DPI)
    
    # Process each page
    results = []
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    for page_num, image_path in enumerate(image_paths, start=1):
        print(f"\n📄 Processing page {page_num}/{len(image_paths)}...")
        
        page_result = {
            "pdf_file": Path(pdf_path).name,
            "pdf_name": pdf_name,
            "page_number": page_num,
            "full_page": {
                "image_path": image_path,
                "description": None,
                "bbox": None
            },
            "regions": []
        }
        
        try:
            # 1. Process full page
            print("  Processing full page...")
            image_base64 = encode_image_to_base64(image_path)
            mime_type = get_image_mime_type(image_path)
            description = describe_image_for_search(image_base64, user_question, mime_type)
            page_result["full_page"]["description"] = description
            
            # 2. Detect regions with bounding boxes
            print("  Detecting regions...")
            boxes = detect_regions_with_bboxes(image_path, min_area=50000, max_regions=10)
            print(f"  Found {len(boxes)} regions")
            
            # 3. Crop and process each region
            if boxes:
                crops_dir = work_dir / f"page_{page_num}_crops"
                crops = crop_regions(image_path, boxes, str(crops_dir))
                
                for crop_idx, crop in enumerate(crops, start=1):
                    print(f"  Processing crop {crop_idx}/{len(crops)}...")
                    
                    crop_base64 = encode_image_to_base64(crop["path"])
                    crop_mime = get_image_mime_type(crop["path"])
                    crop_description = describe_image_for_search(crop_base64, user_question, crop_mime)
                    
                    page_result["regions"].append({
                        "image_path": crop["path"],
                        "bbox": crop["bbox"],  # [x, y, width, height]
                        "description": crop_description
                    })
            
            results.append(page_result)
            
            # Save individual page result
            output_file = Path(OUTPUT_DIR) / f"{pdf_name}_page_{page_num}_with_bboxes.json"
            with open(output_file, "w") as f:
                json.dump(page_result, f, indent=2)
            
            print(f"  ✓ Saved: {output_file}")
            
        except Exception as e:
            print(f"  ❌ Error processing page {page_num}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save combined results
    combined_output = Path(OUTPUT_DIR) / f"{pdf_name}_all_pages_with_bboxes.json"
    with open(combined_output, "w") as f:
        json.dump({
            "pdf_file": Path(pdf_path).name,
            "total_pages": len(image_paths),
            "processed_at": datetime.now().isoformat(),
            "pages": results
        }, f, indent=2)
    
    print(f"\n✅ Complete! Processed {len(results)} pages")
    print(f"   Combined results: {combined_output}")
    print(f"   Output folder: {OUTPUT_DIR}/")
    print(f"   Work folder: {WORK_DIR}/")
    
    return results

def main():
    # Hardcoded PDF path - just change this
    pdf_path = HARDCODED_PDF
    user_question = ""  # Optional: add a question here if needed
    
    if not Path(pdf_path).exists():
        print(f"Error: PDF not found: {pdf_path}")
        sys.exit(1)
    
    process_pdf(pdf_path, user_question)

if __name__ == "__main__":
    main()

