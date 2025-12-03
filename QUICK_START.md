# Quick Start Guide - Image Extraction

## 📁 Where to Save Your PDF Files

**Save your PDF files here:**
```
C:\Users\shine\VLMForPDF\in\
```

Just copy your PDF files directly into the `in/` folder.

## 🚀 How to Run

### Option 1: Process all PDFs in the `in/` folder
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml
```

### Option 2: Process a specific PDF file
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml --pdf "path/to/your/file.pdf"
```

### Option 3: Process specific pages only
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml --pdf "file.pdf" --pages "1,2,3"
```

## 📸 Where to Find Your Images

After running, your images will be saved here:

### Full Page Images:
```
work/YourPDFName/YourPDFName_p001.png
work/YourPDFName/YourPDFName_p002.png
```

### Segmented Crops (the smaller images):
```
work/YourPDFName/YourPDFName_p001_elements/
  ├── YourPDFName_p001_ws01.png    ← Crop 1
  ├── YourPDFName_p001_ws02.png    ← Crop 2
  ├── YourPDFName_p001_ws03.png    ← Crop 3
  └── YourPDFName_p001_ws_overlay.png  ← Debug visualization (green boxes)
```

## 🎯 Quick Test

To test with just one page:
```bash
python extract_drawings_enhanced.py --config config_enhanced.yaml --pdf "in/your_file.pdf" --pages "1"
```

Then check:
- `work/your_file/your_file_p001.png` - Full page
- `work/your_file/your_file_p001_elements/` - All the crops

## ⚙️ Configuration

The config file `config_enhanced.yaml` is already set up with:
- ✅ High quality settings (400 DPI → 600 DPI)
- ✅ Lossless PNG (no compression)
- ✅ Debug overlays enabled (green boxes on detected regions)
- ✅ Direct PDF cropping (best quality)

You can edit `config_enhanced.yaml` to adjust settings if needed.


