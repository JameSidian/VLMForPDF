# Structural Analysis Extraction Guide

## Overview

This mode extracts detailed structural engineering information from PDF drawings, including:
- **Lateral Resisting System**: Bracing, shearwall, moment frame
- **Details & Key Features**: Retaining walls, underpinning, atriums, attachments, moment connections
- **Materials**: Wood, steel, concrete, composite, masonry
- **Sections**: W members, glulam, concrete beams, floating slabs, trusses, joists
- **Levels**: Ground level, Level 1, Level 2, roof, basement
- **Metadata**: Location, dimensions, project type (industrial/commercial), client

## Setup

### 1. Update Config File

Edit `config_structural_analysis.yaml` and add your API key:

```yaml
openai_api_key: "sk-your-actual-key-here"
# OR
anthropic_api_key: "sk-ant-your-actual-key-here"
```

### 2. Place Your PDF

Save your PDF file in the `in/` folder:
```
C:\Users\shine\VLMForPDF\in\your_drawing.pdf
```

## Running Structural Analysis

### Basic Command:
```bash
python extract_drawings_enhanced.py --config config_structural_analysis.yaml --pdf "in/your_drawing.pdf"
```

### Process Specific Pages:
```bash
python extract_drawings_enhanced.py --config config_structural_analysis.yaml --pdf "in/your_drawing.pdf" --pages "1,2,3"
```

### Process All PDFs in `in/` folder:
```bash
python extract_drawings_enhanced.py --config config_structural_analysis.yaml
```

## Output Structure

The script creates a JSON file for each page with this structure:

```json
{
  "document": {
    "file": "your_drawing.pdf",
    "file_name": "your_drawing",
    "total_pages": 5,
    "project_type": "commercial",
    "client": "ABC Construction",
    "location": "123 Main St"
  },
  "page": {
    "page_number": 1,
    "page_id": "your_drawing_page_1",
    "summary": "Detailed summary of the entire page...",
    "overview": {
      "key_elements": ["foundation", "columns", "beams"],
      "drawing_type": "plan",
      "scale": "1/4\" = 1'-0\""
    }
  },
  "images": [
    {
      "image_id": "your_drawing_page_1_full",
      "image_path": "work/your_drawing/your_drawing_p001.png",
      "image_type": "full_page",
      "linked_to_page": 1,
      "linked_to_pdf": "your_drawing",
      "summary": "Detailed summary of this full page image...",
      "structural_analysis": {
        "lateral_resisting_system": "moment_frame",
        "details_and_features": ["moment_connection", "column", "beam"],
        "materials": ["steel", "concrete"],
        "sections": ["w_members", "concrete_beams"],
        "levels": ["ground_level", "level_1"],
        "dimensions": "40'-0\" x 60'-0\"",
        "notes": "Additional observations..."
      },
      "bbox": null
    },
    {
      "image_id": "your_drawing_page_1_crop_1",
      "image_path": "work/your_drawing/your_drawing_p001_elements/your_drawing_p001_ws01.png",
      "image_type": "crop",
      "linked_to_page": 1,
      "linked_to_pdf": "your_drawing",
      "summary": "Detail view showing moment connection...",
      "structural_analysis": {
        "lateral_resisting_system": "moment_frame",
        "details_and_features": ["moment_connection"],
        "materials": ["steel"],
        "sections": ["w_members"],
        "levels": ["level_1"],
        "dimensions": null,
        "notes": null
      },
      "bbox": null
    }
  ],
  "metadata": {
    "extraction_timestamp": "2024-01-15T10:30:00",
    "processing_mode": "structural_analysis",
    "dpi": 400
  }
}
```

## Key Features

### 1. Linked Structure
- Each crop image is linked to its parent page via `linked_to_page`
- All images are linked to the PDF via `linked_to_pdf`
- Full page images are processed first, then crops

### 2. Detailed Summaries
- **Page-level summary**: Overview of the entire page
- **Image-level summary**: Detailed description of each image/crop
- LLM provides comprehensive descriptions of what it sees

### 3. Null Handling
- All fields can be `null` if information is not visible
- The LLM is instructed not to guess - only extract what's clearly visible

### 4. Multiple Images Per Page
- Full page image (always included)
- Crop images (segmented by whitespace detection)
- Each image gets its own analysis

## Output Files

### JSON Files:
```
out/your_drawing_page_1_structural.json
out/your_drawing_page_2_structural.json
...
```

### Images:
```
work/your_drawing/
  ├── your_drawing_p001.png  (full page)
  ├── your_drawing_p001_elements/
  │   ├── your_drawing_p001_ws01.png  (crop 1)
  │   ├── your_drawing_p001_ws02.png  (crop 2)
  │   └── your_drawing_p001_ws_overlay.png  (debug visualization)
  └── ...
```

## Tips

1. **Use Claude for Better Results**: Claude 3.5 Sonnet is better for technical drawings. Set in config:
   ```yaml
   models:
     use_claude_for_technical: true
   vision_provider: "anthropic"
   ```

2. **Adjust Crop Settings**: If crops are too small/large, adjust in config:
   ```yaml
   ws_min_area_px: 180000  # Increase for larger crops
   ws_max_elements_per_page: 20  # Max crops per page
   ```

3. **View Debug Overlays**: Set `ws_debug_overlays: true` to see green boxes around detected regions

4. **Process One Page First**: Test with `--pages "1"` to see results quickly

## Troubleshooting

- **No API key error**: Make sure you've added your API key to the config file
- **No images extracted**: Check that `vision_mode: true` is set
- **Missing fields**: The LLM may not see certain information - null values are expected
- **Poor quality crops**: Increase `dpi_page` to 600 for higher resolution


