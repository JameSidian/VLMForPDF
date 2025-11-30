# JSON Pipeline - Technical Drawing Extraction

A comprehensive pipeline for extracting structured data from technical PDF drawings (architectural, structural, engineering) using OCR, computer vision, and Large Language Models (LLMs).

## Overview

This pipeline converts PDF technical drawings into structured JSON format by:
- Extracting text using OCR (Tesseract)
- Detecting geometric elements (lines, rectangles, circles, patterns)
- Identifying spatial relationships between text and geometry
- Using multi-model LLM approach (Claude 3.5 Sonnet, GPT-4o, Gemini) for structured extraction
- Validating output against JSON schemas
- Supporting cross-sheet context analysis
- Providing RAG (Retrieval-Augmented Generation) capabilities for querying extracted data

## Features

- **Multi-Model LLM Support**: Primary support for Claude 3.5 Sonnet (best for technical drawings), with fallback to GPT-4o and optional Gemini support
- **Spatial Relationship Detection**: Automatically links text annotations to geometric elements (dimensions, labels, notes)
- **Enhanced Vector Extraction**: Detects rectangles, circles, patterns, and classifies line types
- **Cross-Sheet Context**: Analyzes relationships between multiple sheets in a drawing set
- **RAG Integration**: Query extracted drawing data using semantic search
- **Schema Validation**: Ensures output conforms to defined JSON schemas
- **Quality Assessment**: Evaluates text quality and searchability

## Installation

### Prerequisites

**System Dependencies:**
```bash
# macOS
brew install tesseract poppler

# Linux (Ubuntu/Debian)
sudo apt-get install tesseract-ocr poppler-utils

# Windows
# Download Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
# Download Poppler: https://github.com/oschwartz10612/poppler-windows
```

### Python Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements_enhanced.txt
```

3. Set API keys in `config_enhanced.yaml` or as environment variables:
```bash
export OPENAI_API_KEY=your_key_here
export ANTHROPIC_API_KEY=your_key_here  # Optional but recommended
export GOOGLE_API_KEY=your_key_here      # Optional
```

## Quick Start

1. **Place PDF files** in the `in/` directory

2. **Run the extraction pipeline**:
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml
```

3. **Output JSON files** will be generated in the `out/` directory

4. **Validate output**:
```bash
python validate_schema.py schema_sheet_v02.json out/YourPDF_page_1.json
```

## Configuration

Edit `config_enhanced.yaml` to customize:

- **Model Selection**: Choose primary vision model (Claude 3.5 Sonnet recommended)
- **Spatial Relationships**: Enable/disable and adjust tolerance settings
- **Vector Extraction**: Configure what geometric elements to extract
- **Quality Thresholds**: Set minimum text coverage and quality requirements
- **Processing Mode**: Choose `hybrid`, `text_only`, or `vision_only`
- **Debug Options**: Enable intermediate file saving and visualizations

## Project Structure

```
JSON PIPELINE/
├── extract_drawings_enhanced.py    # Main extraction pipeline
├── spatial_relationships.py        # Spatial relationship detection
├── cross_sheet_context.py          # Cross-sheet analysis
├── validate_schema.py             # JSON schema validation
├── config_enhanced.yaml            # Configuration file
├── schema_sheet_v02.json           # Output JSON schema
├── requirements_enhanced.txt       # Python dependencies
├── in/                             # Input PDF directory
├── out/                            # Output JSON directory
├── work/                           # Intermediate processing files
└── rag/                            # RAG system for querying
    ├── parser.py                   # Parse JSON into chunks
    ├── embed_index.py              # Build embedding index
    └── query_rag.py                # Query interface
```

## Usage Examples

### Basic Extraction
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml
```

### Process Specific PDF
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml --pdf "in/YourDrawing.pdf"
```

### Query Extracted Data (RAG)
```bash
cd rag
python query_rag.py "What are the beam sizes on sheet S1.0?"
```

## Output Schema

The pipeline outputs JSON following `schema_sheet_v02.json` structure:
- **Document metadata**: File info, sheet identification, project details
- **Sheet information**: Title, revision, index
- **Overview**: Natural language summary and key items
- **Views**: Different drawing views (plans, elevations, details)
- **Entities**: Extracted elements (walls, beams, columns, etc.)
- **Relationships**: Spatial and logical connections between elements
- **Annotations**: Text, dimensions, notes, leaders

## Advanced Features

### Spatial Relationship Detection
Automatically links text to geometry:
- Dimension text → dimension lines
- Labels → nearby shapes
- Notes → referenced elements
- Leader lines → target elements

### Cross-Sheet Context
Analyzes relationships across multiple sheets:
- Sheet references (e.g., "SEE SHEET S1.0")
- Callout patterns
- Shared design criteria
- Material properties

### RAG System
Query extracted drawing data:
1. Parse JSON files into chunks: `python rag/parser.py`
2. Build embedding index: `python rag/embed_index.py`
3. Query: `python rag/query_rag.py "your question"`

## Troubleshooting

**OCR Issues:**
- Ensure Tesseract is installed and in PATH
- Check `tesseract_lang` setting in config
- Try adjusting `dpi_page` for better image quality

**API Errors:**
- Verify API keys are set correctly
- Check rate limits and quotas
- Adjust `max_retries` and `timeout_seconds` in config

**Memory Issues:**
- Reduce `dpi_page` for large PDFs
- Process pages individually
- Disable `debug_save_intermediates` to save disk space

## Requirements

See `requirements_enhanced.txt` for full dependency list. Key packages:
- `pdf2image`, `PyMuPDF`, `pdfminer.six` - PDF processing
- `pytesseract`, `opencv-python` - OCR and image processing
- `openai`, `anthropic`, `google-generativeai` - LLM clients
- `tenacity` - API retry logic
- `jsonschema` - Schema validation

## License

[Add your license information here]

## Contributing

[Add contribution guidelines if applicable]
