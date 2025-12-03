#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Script: VLM Bounding Box Detection

Tests sending a single page screenshot to VLM (GPT-4o) and getting bounding boxes back.

Usage:
    python test_vlm_bbox_detection.py <pdf_path> [--page PAGE] [--output-dir OUTPUT_DIR]
    python test_vlm_bbox_detection.py <image_path> [--output-dir OUTPUT_DIR]
"""

import os
import json
import base64
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
from openai import OpenAI
from pdf2image import convert_from_path
from PIL import Image, ImageDraw, ImageFont

# Try to load OpenAI API key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable is not set")
client = OpenAI(api_key=api_key)


# =============================
# Helper Functions
# =============================
def find_poppler_path() -> Optional[str]:
    """Try to find Poppler path from common locations or config."""
    # Try common Windows paths
    common_paths = [
        r"C:\poppler-25.11.0\Library\bin",
        r"C:\poppler\Library\bin",
        r"C:\Program Files\poppler\Library\bin",
        os.path.expanduser(r"~\poppler\Library\bin"),
    ]
    
    for path in common_paths:
        if os.path.exists(path):
            return path
    
    # Try environment variable
    env_path = os.getenv("POPPLER_PATH")
    if env_path and os.path.exists(env_path):
        return env_path
    
    return None


def pdf_page_to_image(pdf_path: str, page_num: int = 0, dpi: int = 150) -> str:
    """Convert a single PDF page to image. Returns path to saved image."""
    poppler_path = find_poppler_path()
    
    if poppler_path:
        pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path, first_page=page_num+1, last_page=page_num+1)
    else:
        print("  Warning: No poppler_path found, trying system PATH...")
        pages = convert_from_path(pdf_path, dpi=dpi, first_page=page_num+1, last_page=page_num+1)
    
    if not pages:
        raise ValueError(f"Could not extract page {page_num + 1} from PDF")
    
    # Save to temp location
    output_dir = Path("trial/test_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    pdf_name = Path(pdf_path).stem
    image_path = output_dir / f"{pdf_name}_page_{page_num + 1:03d}.png"
    pages[0].save(image_path, format='PNG', compress_level=6, optimize=True)
    
    print(f"  ✓ Saved page image: {image_path}")
    return str(image_path)


def encode_image_to_base64(image_path: str) -> str:
    """Encode image to base64 for API."""
    with open(image_path, "rb") as f:
        image_data = f.read()
    return base64.b64encode(image_data).decode("utf-8")


def detect_regions_with_vlm(image_path: str) -> List[Dict[str, Any]]:
    """
    Send image to VLM and get bounding boxes for distinct regions.
    
    Returns list of dicts with:
    - label: Description of the region
    - bbox: [x, y, width, height] in pixels
    - type: Type of region (section, detail, elevation, etc.)
    """
    print(f"\n🔍 Sending image to VLM for region detection...")
    print(f"   Image: {Path(image_path).name}")
    
    # Encode image
    image_base64 = encode_image_to_base64(image_path)
    mime_type = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"
    
    # Get image dimensions for validation
    img = Image.open(image_path)
    img_width, img_height = img.size
    print(f"   Image size: {img_width}x{img_height} pixels")
    
    prompt = """Analyze this technical drawing page and identify all distinct regions, details, sections, and components.

For each distinct region (like "BUILDING SECTION", "TRUSS BRACING", "CONNECTION DETAIL", "NOTES", "TITLE BLOCK", etc.), provide:
1. A descriptive label (e.g., "BUILDING SECTION - BARN", "POST BASE CONNECTION", "TRUSS BRACING")
2. Bounding box coordinates in pixels: [x, y, width, height] where:
   - x, y = top-left corner coordinates
   - width, height = dimensions of the bounding box
   - Coordinates are relative to the full page image

Return a JSON object with a "regions" array. Each region object should have:
- "label": string describing the region (be specific, use actual text from the drawing if visible)
- "bbox": [x, y, width, height] in pixels (integers)
- "type": one of ["section", "detail", "elevation", "plan", "notes", "title_block", "other"]

Focus on identifying complete, meaningful regions that would be useful as separate screenshots.
Include padding around each region (about 20-30 pixels) to ensure labels and annotations are captured.
Do not include regions that are too small (less than 100x100 pixels).

Return ONLY valid JSON, no markdown formatting. Example format:
{
  "regions": [
    {
      "label": "BUILDING SECTION - BARN",
      "bbox": [100, 50, 800, 600],
      "type": "section"
    },
    {
      "label": "TRUSS BRACING",
      "bbox": [50, 700, 500, 400],
      "type": "detail"
    }
  ]
}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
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
            response_format={"type": "json_object"},
            max_tokens=2000
        )
        
        result_text = response.choices[0].message.content
        print(f"   ✓ Received response from VLM")
        
        # Parse JSON response
        result = json.loads(result_text)
        regions = result.get("regions", [])
        
        # Validate and normalize bounding boxes
        validated_regions = []
        for i, region in enumerate(regions):
            bbox = region.get("bbox", [])
            if len(bbox) != 4:
                print(f"   ⚠️  Region {i+1}: Invalid bbox format, skipping")
                continue
            
            x, y, w, h = bbox
            
            # Ensure coordinates are within image bounds
            x = max(0, min(int(x), img_width))
            y = max(0, min(int(y), img_height))
            w = min(int(w), img_width - x)
            h = min(int(h), img_height - y)
            
            if w <= 0 or h <= 0:
                print(f"   ⚠️  Region {i+1}: Invalid dimensions, skipping")
                continue
            
            if w < 100 or h < 100:
                print(f"   ⚠️  Region {i+1}: Too small ({w}x{h}), skipping")
                continue
            
            validated_regions.append({
                "label": region.get("label", f"Region {i+1}"),
                "bbox": [x, y, w, h],
                "type": region.get("type", "other")
            })
        
        print(f"   ✓ Validated {len(validated_regions)} regions")
        return validated_regions
        
    except json.JSONDecodeError as e:
        print(f"   ❌ Failed to parse JSON response: {e}")
        print(f"   Response was: {result_text[:500]}")
        return []
    except Exception as e:
        print(f"   ❌ Error calling VLM: {e}")
        import traceback
        traceback.print_exc()
        return []


def visualize_bboxes(image_path: str, regions: List[Dict[str, Any]], output_path: str):
    """Draw bounding boxes on image and save visualization."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        except:
            font = ImageFont.load_default()
    
    # Colors for different region types
    colors = {
        "section": (255, 0, 0),      # Red
        "detail": (0, 255, 0),       # Green
        "elevation": (0, 0, 255),    # Blue
        "plan": (255, 165, 0),       # Orange
        "notes": (128, 0, 128),      # Purple
        "title_block": (255, 192, 203), # Pink
        "other": (128, 128, 128)     # Gray
    }
    
    for i, region in enumerate(regions):
        x, y, w, h = region["bbox"]
        label = region["label"]
        region_type = region.get("type", "other")
        color = colors.get(region_type, colors["other"])
        
        # Draw rectangle
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        
        # Draw label background
        label_text = f"{i+1}. {label}"
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # Label background
        draw.rectangle(
            [x, y - text_height - 4, x + text_width + 8, y],
            fill=color,
            outline=color
        )
        
        # Label text
        draw.text((x + 4, y - text_height - 2), label_text, fill=(255, 255, 255), font=font)
    
    img.save(output_path)
    print(f"  ✓ Saved visualization: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Test VLM bounding box detection on a single page",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test on a PDF page
  python test_vlm_bbox_detection.py "in/drawing.pdf" --page 1
  
  # Test on an existing image
  python test_vlm_bbox_detection.py "trial/pdf_screenshots/page_001.png"
        """
    )
    parser.add_argument("input_path", help="Path to PDF file or image file")
    parser.add_argument("--page", type=int, default=0, help="Page number (0-indexed) if input is PDF (default: 0)")
    parser.add_argument("--output-dir", "-o", default="trial/test_output", help="Output directory (default: trial/test_output)")
    parser.add_argument("--dpi", type=int, default=150, help="DPI for PDF conversion (default: 150)")
    
    args = parser.parse_args()
    
    input_path = Path(args.input_path)
    if not input_path.exists():
        print(f"❌ Error: File not found: {input_path}")
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("VLM Bounding Box Detection Test")
    print("=" * 60)
    
    # Step 1: Get image (convert PDF if needed)
    if input_path.suffix.lower() == ".pdf":
        print(f"\n📄 Converting PDF page {args.page + 1} to image...")
        image_path = pdf_page_to_image(str(input_path), args.page, dpi=args.dpi)
    else:
        print(f"\n🖼️  Using existing image...")
        image_path = str(input_path)
    
    # Step 2: Send to VLM for bounding box detection
    regions = detect_regions_with_vlm(image_path)
    
    if not regions:
        print("\n❌ No regions detected. Exiting.")
        return
    
    # Step 3: Display results
    print(f"\n📊 Results: Found {len(regions)} regions")
    print("-" * 60)
    for i, region in enumerate(regions, 1):
        x, y, w, h = region["bbox"]
        print(f"{i}. {region['label']}")
        print(f"   Type: {region.get('type', 'other')}")
        print(f"   BBox: [{x}, {y}, {w}, {h}] (width={w}, height={h})")
        print()
    
    # Step 4: Save results
    results_file = output_dir / f"{Path(image_path).stem}_bboxes.json"
    with open(results_file, "w") as f:
        json.dump({
            "image_path": image_path,
            "regions": regions,
            "total_regions": len(regions)
        }, f, indent=2)
    print(f"  ✓ Saved results: {results_file}")
    
    # Step 5: Create visualization
    viz_file = output_dir / f"{Path(image_path).stem}_bboxes_visualized.png"
    visualize_bboxes(image_path, regions, str(viz_file))
    
    print("\n" + "=" * 60)
    print("✅ Test complete!")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  - Results JSON: {results_file}")
    print(f"  - Visualization: {viz_file}")


if __name__ == "__main__":
    main()

