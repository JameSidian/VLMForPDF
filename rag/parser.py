# rag/parser.py
import os, json
from pathlib import Path
from datetime import date

# paths
PIPELINE_OUT = Path("/Users/jameshinsperger/Desktop/Desktop - MacBook Pro (2)/Visual Studio/JSON PIPELINE/out")
CHUNKS_DIR = Path("chunks")
CHUNKS_DIR.mkdir(exist_ok=True)

def make_chunk(id_suffix, sheet_id, sheet_title, chunk_type, text, metadata):
    return {
        "id": f"{sheet_id}-{id_suffix}",
        "sheet_id": sheet_id,
        "sheet_title": sheet_title,
        "chunk_type": chunk_type,
        "text": text,
        "metadata": {
            **metadata,
            "created_at": str(date.today())
        }
    }

def parse_file(json_file):
    with open(json_file, "r") as f:
        data = json.load(f)

    doc_meta = data.get("doc", {})
    sheet = data.get("sheet", {})

    sheet_id = sheet.get("id", f"page-{data.get('page_no', 'UNKNOWN')}")
    sheet_title = sheet.get("title", f"Page {data.get('page_no', '?')}")

    base_meta = {
        "project": doc_meta.get("project", "Unknown Project"),
        "discipline": "Structural",   # adjust if needed later
        "page_no": sheet.get("index"),
        "drawing_title": sheet_title,
        "source_file": doc_meta.get("file", "Unknown Source")
    }

    chunks = []

    # Helper: extract text safely
    def extract_text(obj):
        if isinstance(obj, str):
            return obj
        if isinstance(obj, dict):
            return obj.get("nl_summary") or obj.get("text") or obj.get("raw_text")
        return None

    # Loop through all top-level keys except metadata
    for section, value in data.items():
        if section in ["doc", "sheet", "confidences"]:
            continue

        # Case 1: Single dict
        if isinstance(value, dict):
            for k, v in value.items():
                txt = extract_text(v) or extract_text(value)
                if txt:
                    print(f"[{json_file.name}] Found text in {section}.{k}: {txt[:60]}...")
                    chunks.append(make_chunk(f"{section}-{k}", sheet_id, sheet_title,
                                             section, txt, base_meta))

        # Case 2: List of items
        elif isinstance(value, list):
            for i, item in enumerate(value):
                txt = extract_text(item)
                if txt:
                    cid = item.get("id", f"{section}-{i}") if isinstance(item, dict) else f"{section}-{i}"
                    print(f"[{json_file.name}] Found text in {section}[{i}]: {txt[:60]}...")
                    chunks.append(make_chunk(cid, sheet_id, sheet_title,
                                             section, txt, base_meta))

        # Case 3: Raw string
        elif isinstance(value, str):
            print(f"[{json_file.name}] Found raw string in {section}: {value[:60]}...")
            chunks.append(make_chunk(section, sheet_id, sheet_title,
                                     section, value, base_meta))

    print(f"[{json_file.name}] Parsed {len(chunks)} chunks")
    return chunks

def main():
    all_chunks = []
    files = list(PIPELINE_OUT.glob("simple shed example (2)_page_*.json"))
    print(f"🔎 Found {len(files)} files matching glob")

    for f in files:
        print(f"📂 Opening {f.name}")
        chunks = parse_file(f)
        for c in chunks:
            # write each chunk separately
            out_file = CHUNKS_DIR / f"{c['id']}.json"
            with open(out_file, "w") as out:
                json.dump(c, out, indent=2)
        all_chunks.extend(chunks)

    # also save merged
    with open("all_chunks.json", "w") as f:
        json.dump(all_chunks, f, indent=2)

    print(f"✅ Extracted {len(all_chunks)} total chunks into {CHUNKS_DIR}")

if __name__ == "__main__":
    main()
