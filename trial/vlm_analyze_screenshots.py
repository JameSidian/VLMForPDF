#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM Analysis Script for Screenshots

Processes screenshots from a folder and sends them to VLM (Vision Language Model)
to extract detailed structural analysis information and populate JSON files.

Usage:
    Edit the SCREENSHOT_FOLDER_PATH variable in the script to point to your screenshots folder.
    Then run: python vlm_analyze_screenshots.py
"""

import os
import sys
import json
import base64
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# =============================
# CONFIGURATION - Edit this path
# =============================
# Set the path to your screenshot folder here
SCREENSHOT_FOLDER_PATH = r"C:\Users\shine\VLMForPDF\trial\pdf_screenshots\screenshots6"

# Output folder for JSON files (will be created in trial folder)
OUTPUT_FOLDER = r"C:\Users\shine\VLMForPDF\trial\vlm_output"

# VLM model to use
VLM_MODEL = "gpt-4o-mini"  # or "gpt-4o" for higher quality

# Parallel processing configuration
MAX_WORKERS = 5  # Number of parallel API calls


# =============================
# Helper Functions
# =============================
def encode_image_to_base64(image_path: str) -> str:
    """Read image file and encode to base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_mime_type(image_path: str) -> str:
    """Determine MIME type from file extension"""
    ext = Path(image_path).suffix.lower()
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return mime_types.get(ext, "image/png")


def extract_page_info_from_filename(filename: str) -> Dict[str, Any]:
    """
    Extract page number and PDF name from filename.
    Handles patterns like:
    - "document_p001.png" -> page 1
    - "document_p002_ws01.png" -> page 2, crop 1
    - "document_page_1.png" -> page 1
    """
    filename_no_ext = Path(filename).stem
    
    # Try to extract page number
    page_match = re.search(r'_p(\d+)', filename_no_ext)
    if not page_match:
        page_match = re.search(r'_page[_\s](\d+)', filename_no_ext, re.IGNORECASE)
    
    page_num = int(page_match.group(1)) if page_match else 1
    
    # Check if it's a crop (has _ws## or _crop##)
    is_crop = bool(re.search(r'_ws\d+|_crop\d+|_element\d+', filename_no_ext))
    
    # Extract crop number if present
    crop_num = None
    crop_match = re.search(r'_(?:ws|crop|element)(\d+)', filename_no_ext)
    if crop_match:
        crop_num = int(crop_match.group(1))
    
    # Extract PDF name (everything before _p###)
    pdf_name_match = re.match(r'(.+?)_p\d+', filename_no_ext)
    if pdf_name_match:
        pdf_name = pdf_name_match.group(1)
    else:
        # Fallback: remove extension and common suffixes
        pdf_name = re.sub(r'_(?:page|p)\d+.*$', '', filename_no_ext)
    
    return {
        "page_number": page_num,
        "pdf_name": pdf_name,
        "is_crop": is_crop,
        "crop_number": crop_num
    }


# =============================
# VLM Analysis Functions
# =============================
def analyze_image_with_vlm(
    client: OpenAI,
    image_base64: str,
    mime_type: str,
    image_path: str,
    is_crop: bool = False
) -> str:
    """
    Send image to VLM and get comprehensive detailed text description.
    Returns a detailed text description with all extracted information.
    Similar to the example script - high quality extraction without structured JSON.
    """
    
    # Build comprehensive prompt for structural analysis (similar to example script)
    image_type_desc = "a cropped detail/element" if is_crop else "a full page"
    
    prompt = f"""You are an expert technical document analyzer. Examine this {image_type_desc} exhaustively and provide a comprehensive description.

Provide an extremely detailed description covering ALL of the following:

**1. DOCUMENT IDENTIFICATION:**
- What type of document is this? (structural drawing, architectural detail, building code section, calculation sheet, specification, photo, sketch, table, diagram, etc.)
- Any title, heading, or document name visible
- Project number, drawing number, revision number, date
- Company name, engineer/architect stamps, or signatures

**2. ALL VISIBLE TEXT - Transcribe everything you can read:**
- Headers, titles, labels
- Notes, annotations, callouts
- Dimensions and measurements (with units)
- Reference numbers, grid lines, section marks
- Table contents, column headers, data values
- Code sections, clause numbers, requirements
- Any fine print or smaller text

**3. TECHNICAL CONTENT:**
- Structural members shown (beams, columns, connections, etc.) with sizes if visible
- Material specifications (steel grades, concrete strength, wood species)
- Connection details, fasteners, welds
- Spacing, pitch, gauges
- Load values, design criteria
- Code references (NBCC, ASCE, CSA, etc.)

**4. STRUCTURAL ELEMENTS AND MEMBERS:**
- List ALL structural members with their types (beam, column, connection, etc.)
- Member sizes if specified (e.g., 'W12x26', 'W14x90')
- Materials for each member (steel grade, concrete strength, wood species)
- Locations of members on the drawing
- Descriptions of each member's function and characteristics

**5. CONNECTIONS AND JOINTS:**
- Type of connections (moment connection, bolted, welded, etc.)
- Which members are connected to each other
- Fastener details (bolt sizes, weld types, etc.)
- Connection details and specifications

**6. GRAPHICAL ELEMENTS:**
- What is being depicted in the drawing/diagram
- Scale if shown
- Section cuts, detail callouts
- Symbols and their meaning
- Hatching patterns, line types

**7. TECHNICAL SPECIFICATIONS:**
- Load values (wind, snow, live, dead loads)
- Design criteria and code references
- Material specifications in detail
- Any calculation notes or requirements

**8. CONTEXT FOR SEARCH:**
- What engineering topic does this relate to?
- What would someone search for to find related information?
- Key technical terms that should be used for retrieval

Be thorough - every piece of text and every detail matters for search accuracy."""

    try:
        response = client.chat.completions.create(
            model=VLM_MODEL,
            messages=[
                {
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
                }
            ],
            max_tokens=2000  # Same as example script for faster processing
        )
        
        content = response.choices[0].message.content.strip()
        return content
        
    except Exception as e:
        print(f"    ❌ Error calling VLM: {e}")
        raise


def build_json_output(
    image_path: str,
    description: str,
    page_info: Dict[str, Any],
    relative_image_path: str
) -> Dict[str, Any]:
    """
    Build a simple JSON output structure with the detailed text description.
    """
    pdf_name = page_info["pdf_name"]
    page_num = page_info["page_number"]
    is_crop = page_info["is_crop"]
    crop_num = page_info.get("crop_number")
    
    # Format image ID
    if is_crop and crop_num:
        image_id = f"{pdf_name}_page_{page_num}_crop_{crop_num}"
        image_type = "crop"
    else:
        image_id = f"{pdf_name}_page_{page_num}_full"
        image_type = "full_page"
    
    # Build simple output structure with the detailed description
    output = {
        "document": {
            "file": f"{pdf_name}.pdf",
            "file_name": pdf_name,
            "total_pages": None,
            "project_type": None,
            "client": None,
            "location": None
        },
        "page": {
            "page_number": page_num,
            "page_id": f"{pdf_name}_page_{page_num}",
            "summary": description[:500] + "..." if len(description) > 500 else description,  # Brief summary
            "overview": {
                "key_elements": [],
                "drawing_type": None,
                "scale": None
            }
        },
        "images": [
            {
                "image_id": image_id,
                "image_path": relative_image_path,
                "image_type": image_type,
                "linked_to_page": page_num,
                "linked_to_pdf": pdf_name,
                "description": description,  # Full detailed description
                "description_length": len(description),
                "word_count": len(description.split()),
                "bbox": None
            }
        ],
        "metadata": {
            "extraction_timestamp": datetime.now().isoformat(),
            "processing_mode": "vlm_text_analysis",
            "vlm_model": VLM_MODEL
        }
    }
    
    return output


# =============================
# Single Image Processing Function
# =============================
def process_single_image(
    image_file: Path,
    output_path: Path,
    screenshot_path: Path,
    client: OpenAI,
    vlm_model: str,
    index: int,
    total: int
) -> Dict[str, Any]:
    """
    Process a single image - designed to be called in parallel.
    Returns a result dictionary with status information.
    """
    try:
        print(f"\n[{index}/{total}] Processing: {image_file.name}")
        
        # Extract page information
        page_info = extract_page_info_from_filename(image_file.name)
        print(f"    Page: {page_info['page_number']}, PDF: {page_info['pdf_name']}")
        if page_info['is_crop']:
            print(f"    Type: Crop #{page_info.get('crop_number', '?')}")
        else:
            print(f"    Type: Full page")
        
        # Encode image
        print(f"    📸 Encoding image...")
        image_base64 = encode_image_to_base64(str(image_file))
        mime_type = get_image_mime_type(str(image_file))
        
        # Analyze with VLM
        print(f"    🤖 Sending to {vlm_model}...")
        description = analyze_image_with_vlm(
            client,
            image_base64,
            mime_type,
            str(image_file),
            is_crop=page_info['is_crop']
        )
        
        # Build JSON output
        print(f"    📝 Building JSON structure...")
        relative_image_path = str(image_file.relative_to(screenshot_path.parent.parent))
        output_json = build_json_output(
            str(image_file),
            description,
            page_info,
            relative_image_path
        )
        
        # Save JSON file
        json_filename = f"{image_file.stem}_analysis.json"
        json_path = output_path / json_filename
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(output_json, f, indent=2, ensure_ascii=False)
        
        print(f"    ✅ Saved: {json_path}")
        return {"status": "success", "file": image_file.name}
        
    except Exception as e:
        print(f"    ❌ Error processing {image_file.name}: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "failed", "file": image_file.name, "error": str(e)}


# =============================
# Main Processing Function
# =============================
def process_screenshots(screenshot_folder: str, output_folder: str):
    """
    Process all images in the screenshot folder and generate JSON files.
    Uses parallel processing with ThreadPoolExecutor for faster execution.
    """
    screenshot_path = Path(screenshot_folder)
    output_path = Path(output_folder)
    
    if not screenshot_path.exists():
        print(f"❌ Error: Screenshot folder not found: {screenshot_folder}")
        sys.exit(1)
    
    # Create output folder
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.webp'}
    image_files = [
        f for f in screenshot_path.rglob('*')
        if f.suffix.lower() in image_extensions and f.is_file()
    ]
    
    if not image_files:
        print(f"❌ No image files found in: {screenshot_folder}")
        sys.exit(1)
    
    print(f"{'='*60}")
    print(f"VLM Screenshot Analysis (Parallel Processing)")
    print(f"{'='*60}")
    print(f"Screenshot folder: {screenshot_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Found {len(image_files)} image(s)")
    print(f"VLM Model: {VLM_MODEL}")
    print(f"Parallel workers: {MAX_WORKERS}")
    print(f"{'='*60}\n")
    
    # Initialize OpenAI client (thread-safe, can be shared across threads)
    try:
        client = OpenAI()
    except Exception as e:
        print(f"❌ Error initializing OpenAI client: {e}")
        print("Make sure you have OPENAI_API_KEY set in your .env file")
        sys.exit(1)
    
    # Process images in parallel
    processed_count = 0
    failed_count = 0
    
    # Sort images for consistent ordering
    sorted_images = sorted(image_files)
    
    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        futures = {}
        for i, image_file in enumerate(sorted_images, 1):
            future = executor.submit(
                process_single_image,
                image_file,
                output_path,
                screenshot_path,
                client,  # Share the same client (thread-safe)
                VLM_MODEL,
                i,
                len(sorted_images)
            )
            futures[future] = image_file
        
        # Process completed tasks as they finish
        for future in as_completed(futures):
            result = future.result()
            if result["status"] == "success":
                processed_count += 1
            else:
                failed_count += 1
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Processing Complete!")
    print(f"{'='*60}")
    print(f"✅ Successfully processed: {processed_count}")
    if failed_count > 0:
        print(f"❌ Failed: {failed_count}")
    print(f"\nJSON files saved to: {output_path.absolute()}")
    print(f"{'='*60}\n")


# =============================
# Main Entry Point
# =============================
def main():
    """Main function - edit SCREENSHOT_FOLDER_PATH at the top of the script"""
    
    if not SCREENSHOT_FOLDER_PATH:
        print("❌ Error: SCREENSHOT_FOLDER_PATH not set!")
        print("Please edit the script and set SCREENSHOT_FOLDER_PATH to your screenshots folder.")
        sys.exit(1)
    
    process_screenshots(SCREENSHOT_FOLDER_PATH, OUTPUT_FOLDER)


if __name__ == "__main__":
    main()

