#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io, json, base64, argparse, time, signal, sys, math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import fitz  # PyMuPDF
from PIL import Image
import yaml
import httpx
from openai import OpenAI

# ------------------------------
# Logging
# ------------------------------
def ts() -> str: return time.strftime("%H:%M:%S")
def log(msg: str): print(f"[{ts()}] {msg}", flush=True)
def warn(msg: str): print(f"[{ts()}] WARNING: {msg}", flush=True)
def hr(): print("-" * 72, flush=True)

# ------------------------------
# Config helpers
# ------------------------------
def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def make_http_client(connect=600.0, read=600.0, write=600.0, pool=30.0, max_conn=8):
    timeout = httpx.Timeout(connect=connect, read=read, write=write, pool=pool)
    return httpx.Client(timeout=timeout,
                        limits=httpx.Limits(max_connections=max_conn, max_keepalive_connections=0),
                        http2=False)

def get_client(cfg: Dict[str, Any], http: httpx.Client) -> OpenAI:
    api_key = cfg.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OpenAI API key. Put 'openai_api_key' in config.yaml or export OPENAI_API_KEY.")
    return OpenAI(api_key=api_key, http_client=http)

def ensure_dirs(out_dir: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

# ------------------------------
# Rendering
# ------------------------------
def page_to_pil(page: "fitz.Page", dpi: int = 120, max_px: int = 2048) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    w0, h0 = img.size
    m = max(w0, h0)
    if m > max_px:
        s = max_px / float(m)
        img = img.resize((int(w0*s), int(h0*s)), Image.LANCZOS)
    return img

def pil_to_jpeg_bytes(img: Image.Image, quality: int = 85) -> Tuple[bytes, str]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True, subsampling=1)
    return buf.getvalue(), "image/jpeg"

def grid_from_str(s: str) -> Tuple[int,int]:
    s = s.lower().strip().replace("×", "x")
    if "x" not in s: return (2,2)
    a,b = s.split("x")
    return (max(1,int(a)), max(1,int(b)))

def tile_image(img: Image.Image, grid: Tuple[int,int]=(2,2), overlap_px: int = 24) -> List[Tuple[Image.Image, Dict[str,int]]]:
    W,H = img.size
    rows, cols = grid
    tiles: List[Tuple[Image.Image, Dict[str,int]]] = []
    tile_w = math.ceil(W/cols)
    tile_h = math.ceil(H/rows)
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, c*tile_w - (overlap_px if c>0 else 0))
            y0 = max(0, r*tile_h - (overlap_px if r>0 else 0))
            x1 = min(W, (c+1)*tile_w + (overlap_px if c<cols-1 else 0))
            y1 = min(H, (r+1)*tile_h + (overlap_px if r<rows-1 else 0))
            crop = img.crop((x0,y0,x1,y1))
            tiles.append((crop, {"x0":x0,"y0":y0,"x1":x1,"y1":y1,"row":r,"col":c}))
    return tiles

# ------------------------------
# Prompts
# ------------------------------
def instruction_block_page(page_no: int) -> str:
    return (
        "You are a structural drawing interpreter. Return strictly JSON per schema.\n"
        f"This is PAGE {page_no} of the drawing set.\n"
        "Tasks:\n"
        "- TRANSCRIBE all dimension strings exactly as printed (e.g., '60'-0\"').\n"
        "- Populate both 'text' and 'attrs.raw_text' with the original string.\n"
        "- For value/unit: extract numeric value only if clear, otherwise null.\n"
        "- DO NOT infer or approximate. DO NOT convert scale.\n"
        "- Capture schedules/notes verbatim in attrs.raw_text and also add nl_summary.\n"
        "- Provide overview.nl_summary and overview.key_items.\n"
        "- If a callout references another sheet (e.g., 'SEE S4.0'), capture it as an entity of type 'sheet_reference' with raw_text, and add a relation {type:'references', from:callout_id, to:'S4.0'}."
    )

def instruction_block_tile(page_no: int, bbox: Dict[str,int]) -> str:
    return (
        "You are a structural drawing interpreter. Return strictly JSON per schema.\n"
        f"This is PAGE {page_no} of the drawing set.\n"
        "Tasks:\n"
        "- TRANSCRIBE all dimension strings exactly as printed (e.g., '60'-0\"').\n"
        "- Populate both 'text' and 'attrs.raw_text' with the original string.\n"
        "- For value/unit: extract numeric value only if clear, otherwise null.\n"
        "- DO NOT infer or approximate. DO NOT convert scale.\n"
        "- Capture schedules/notes verbatim in attrs.raw_text and also add nl_summary.\n"
        "- Provide overview.nl_summary and overview.key_items.\n"
        "- If a callout references another sheet (e.g., 'SEE S4.0'), capture it as an entity of type 'sheet_reference' with raw_text, and add a relation {type:'references', from:callout_id, to:'S4.0'}."
    )

# ------------------------------
# JSON helpers
# ------------------------------
def safe_json_parse(s: str, where: str) -> Dict[str,Any]:
    try: return json.loads(s)
    except Exception as e:
        warn(f"{where}: JSON parse failed ({e!r}); returning {{}}")
        return {}

def deduplicate(items: List[Dict[str,Any]], key_fields=("id","text")) -> List[Dict[str,Any]]:
    seen=set(); out=[]
    for it in items:
        # build a fingerprint from chosen fields
        fp=tuple(it.get(k) for k in key_fields if k in it)
        if fp in seen: continue
        seen.add(fp); out.append(it)
    return out

def deduplicate_page(page: Dict[str,Any]) -> Dict[str,Any]:
    for section in ("views","dimensions","entities","notes"):
        if section in page and isinstance(page[section],list):
            page[section]=deduplicate(page[section])
    return page

# ------------------------------
# Vision calls
# ------------------------------
def call_vision(client: OpenAI, schema: Dict[str,Any], model: str,
                content: List[Dict[str,Any]], schema_name: str,
                timeout: float = 90.0, where: str = "") -> Dict[str,Any]:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role":"system","content":"Output JSON only."},{"role":"user","content": content}],
            response_format={"type":"json_schema","json_schema":{"name":schema_name,"schema":schema,"strict":False}},
            stream=False, timeout=timeout,
        )
        return safe_json_parse(resp.choices[0].message.content or "{}", where=where)
    except Exception as e:
        warn(f"{where}: call failed: {e!r}")
        return {}

def call_full_page(client, schema, model, page_img, page_no, timeout=600.0):
    buf = io.BytesIO(); page_img.save(buf,"JPEG",quality=85)
    img_bytes = buf.getvalue()
    content = [{"type":"text","text": instruction_block_page(page_no)},
               {"type":"image_url","image_url":{"url": "data:image/jpeg;base64,"+base64.b64encode(img_bytes).decode("utf-8")}}]
    return call_vision(client,schema,model,content,"sheet_page",timeout,where=f"P{page_no} full-page")

def call_tile(client, schema, model, crop, bbox, page_no, timeout=600.0):
    img_bytes, mime = pil_to_jpeg_bytes(crop,quality=85)
    content = [{"type":"text","text": instruction_block_tile(page_no,bbox)},
               {"type":"image_url","image_url":{"url": f"data:{mime};base64,"+base64.b64encode(img_bytes).decode("utf-8")}}]
    return call_vision(client,schema,model,content,"sheet_tile",timeout,where=f"P{page_no} tile")

# ------------------------------
# Driver
# ------------------------------
def run(pdf_path: str, cfg_path: str, pages: Optional[str] = None,
        full_page: bool = True, tiles: str = "2x2", tile_overlap: int = 24,
        concurrency: int = 6, dpi: int = 140, max_px: int = 2048,
        request_timeout: float =600.0):

    hr(); log("Starting drawing-to-JSON pipeline")

    cfg = load_cfg(cfg_path)
    client = get_client(cfg, http=make_http_client(read=request_timeout+10))
    model = cfg.get("vision_model","gpt-5")
    out_dir = cfg.get("output_dir","./out"); ensure_dirs(out_dir)

    with open(cfg["schema_path"],"r") as f: schema = json.load(f)

    doc = fitz.open(pdf_path)
    sel=None
    if pages:
        sel=set()
        for part in pages.split(","):
            if "-" in part: a,b=map(int,part.split("-")); sel.update(range(a,b+1))
            else: sel.add(int(part))

    for idx in range(doc.page_count):
        pno=idx+1
        if sel and pno not in sel: continue
        page=doc.load_page(idx); img=page_to_pil(page,dpi=dpi,max_px=max_px)

        # full-page first
        full = call_full_page(client,schema,model,img,pno,timeout=request_timeout)

        # tiles for detail
        rows,cols = grid_from_str(tiles); tileset=tile_image(img,(rows,cols),overlap_px=tile_overlap)
        results=[]
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures=[ex.submit(call_tile,client,schema,model,crop,bbox,pno,request_timeout) for crop,bbox in tileset]
            for fut in as_completed(futures): results.append(fut.result())

        # merge
        if "views" in full and results:
            for tj in results:
                for k in ("views","dimensions","entities","notes"):
                    if k in tj: full.setdefault(k,[]).extend(tj.get(k,[]))

        # deduplicate
        full = deduplicate_page(full)

        out_path=Path(out_dir)/f"{Path(pdf_path).stem}_page_{pno}.json"
        with open(out_path,"w") as f: json.dump(full,f,indent=2)
        log(f"[P{pno}] Saved JSON → {out_path}")

    doc.close(); hr()

# ------------------------------
# CLI
# ------------------------------
if __name__=="__main__":
    signal.signal(signal.SIGINT, lambda s,f:(log("Interrupted"), sys.exit(130)))
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="config.yaml")
    ap.add_argument("--pdf",required=True)
    ap.add_argument("--pages",default=None)
    ap.add_argument("--full-page",action="store_true")
    ap.add_argument("--tiles",default="2x2")
    ap.add_argument("--tile-overlap",type=int,default=24)
    ap.add_argument("--concurrency",type=int,default=6)
    ap.add_argument("--vision-dpi",type=int,default=140)
    ap.add_argument("--max-px",type=int,default=2048)
    ap.add_argument("--request-timeout",type=float,default=600.0)
    args=ap.parse_args()
    run(args.pdf,args.config,args.pages,full_page=args.full_page,
        tiles=args.tiles,tile_overlap=args.tile_overlap,
        concurrency=args.concurrency,dpi=args.vision_dpi,max_px=args.max_px,
        request_timeout=args.request_timeout)
