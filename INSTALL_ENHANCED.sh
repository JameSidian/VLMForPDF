#!/bin/bash
# Installation script for enhanced version

echo "Installing enhanced drawing extraction dependencies..."
echo ""

# Check if we're in a venv
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  No virtual environment detected."
    echo "   It's recommended to use a venv. Continuing anyway..."
    echo ""
fi

# Install base requirements
echo "1. Installing base requirements..."
pip install -q pdf2image pillow pytesseract pyyaml jsonschema numpy opencv-python PyMuPDF pdfminer.six openai tenacity

echo "✓ Base requirements installed"
echo ""

# Install Anthropic (optional but recommended)
echo "2. Installing Anthropic (Claude) - RECOMMENDED for technical drawings"
pip install -q anthropic && echo "✓ Anthropic installed" || echo "⚠️  Anthropic installation failed"
echo ""

# Install Google AI (optional)
echo "3. Installing Google AI (Gemini) - Optional"
pip install -q google-generativeai && echo "✓ Google AI installed" || echo "⚠️  Google AI installation failed"
echo ""

echo "================================"
echo "Installation complete!"
echo ""
echo "Next steps:"
echo "1. Set your API keys:"
echo "   export OPENAI_API_KEY='your-key'"
echo "   export ANTHROPIC_API_KEY='your-key'  # Optional but recommended"
echo ""
echo "2. Test the installation:"
echo "   python extract_drawings_enhanced.py --pdf './in/simple shed example (2).pdf' --pages 1"
echo ""
echo "3. Check the output:"
echo "   ls -lh out/*_enhanced.json"
echo ""
echo "For more info, see:"
echo "- QUICK_START_ENHANCED.md"
echo "- README_ENHANCED.md"
echo "================================"


