"""
Student Verification System — Flask Web App
Run: python app.py
Open: http://localhost:5000
Fast MJPEG stream — no Streamlit, no lag.
"""

import cv2
import numpy as np
import pickle
import os
import csv
import time
from datetime import datetime
from collections import deque
from flask import Flask, Response, render_template_string, jsonify, request
import threading

# ══════════════════════════════════════════════
#  PATHS — auto-detect from same folder
# ══════════════════════════════════════════════
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DB_FILE   = os.path.join(BASE_DIR, "face_db.pkl")
LOG_FILE  = os.path.join(BASE_DIR, "logs.csv")
YOLO_PATH = next((os.path.join(BASE_DIR, n) for n in
                  ["best (1).pt", "best.pt", "best_1.pt"]
                  if os.path.exists(os.path.join(BASE_DIR, n))), None)

# ══════════════════════════════════════════════
#  SETTINGS
# ══════════════════════════════════════════════
MODEL_NAME      = "SFace"
THRESHOLD       = 0.40
SMOOTH_N        = 5
PROCESS_EVERY   = 3
ID_CARD_CLASS   = 6
MIN_CARD_WIDTH  = 200
MIN_CARD_HEIGHT = 120
FONT            = cv2.FONT_HERSHEY_SIMPLEX

COLORS = {1:(50,210,50), 2:(0,165,255), 3:(255,200,0), 4:(180,50,255), 0:(80,80,80)}

STATE_FACE    = "FACE"
STATE_WEARING = "WEARING"
STATE_VERIFY  = "VERIFY"
STATE_RESULT  = "RESULT"

# ══════════════════════════════════════════════
#  SHARED STATE
# ══════════════════════════════════════════════
lock = threading.Lock()
state = {
    "app_state":          STATE_FACE,
    "frame_count":        0,
    "histories":          {},
    "last_results":       [],
    "confirmed_entry":    None,
    "wearing_status":     None,
    "is_valid":           False,
    "result_timer":       0,
    "last_logged":        "",
    "ocr_done":           False,
    "id_stable":          0,
    "wearing_frames":     0,
    "not_wearing_frames": 0,
    "logs":               [],
    "status_msg":         "Initializing...",
    "latest_frame":       None,
    "threshold":          THRESHOLD,
}

def s_get(k):
    with lock: return state[k]
def s_set(k, v):
    with lock: state[k] = v
def s_up(d):
    with lock: state.update(d)

def add_log(msg):
    now = datetime.now().strftime("%H:%M:%S")
    with lock:
        state["logs"].insert(0, f"[{now}] {msg}")
        if len(state["logs"]) > 50:
            state["logs"] = state["logs"][:50]

def reset_all():
    s_up({
        "app_state": STATE_FACE, "frame_count": 0,
        "histories": {}, "last_results": [],
        "confirmed_entry": None, "wearing_status": None,
        "is_valid": False, "result_timer": 0,
        "last_logged": "", "ocr_done": False,
        "id_stable": 0, "wearing_frames": 0, "not_wearing_frames": 0,
        "status_msg": "Ready — look at camera",
    })
    add_log("System reset.")

# ══════════════════════════════════════════════
#  LOAD MODELS
# ══════════════════════════════════════════════
print("Loading database...")
with open(DB_FILE, "rb") as f:
    database = pickle.load(f)
print(f"Loaded {len(database)} students.")

print("Loading face model...")
from deepface import DeepFace
dummy = np.zeros((112,112,3), dtype=np.uint8)
DeepFace.represent(img_path=dummy, model_name=MODEL_NAME,
                   detector_backend="skip", enforce_detection=False)
print("Face model ready.")

print("Loading YOLO...")
from ultralytics import YOLO
id_model = YOLO(YOLO_PATH) if YOLO_PATH else None
print("YOLO ready." if id_model else "YOLO not found — ID card detection disabled.")

print("Loading OCR...")
import easyocr
reader = easyocr.Reader(['en'], gpu=False)
print("OCR ready.\n")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name","RegNo","Dept","Date","Time","Step","Status"])

# ══════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════
def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-6)

def match_face(emb):
    thr = s_get("threshold")
    best_entry, best_sim = None, -1
    for entry in database:
        sim = cosine_sim(emb, entry["mean_emb"])
        if sim > best_sim:
            best_sim = sim; best_entry = entry
    return (best_entry, int(best_sim*100)) if best_sim >= thr else (None, int(best_sim*100))

def detect_id_card(frame):
    if id_model is None: return None, None
    res = id_model(frame, verbose=False)[0]
    best_conf, best_box = 0, None
    for box in res.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls == ID_CARD_CLASS and conf > 0.25 and conf > best_conf:
            best_conf = conf
            best_box  = tuple(map(int, box.xyxy[0]))
    if best_box:
        x1,y1,x2,y2 = best_box
        w=x2-x1; h=y2-y1
        return best_box, ("close" if w>=MIN_CARD_WIDTH and h>=MIN_CARD_HEIGHT else "far")
    return None, None

def preprocess_for_ocr(img):
    results = []
    h, w = img.shape[:2]
    big = cv2.resize(img, (w*3, h*3), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    results.append(clahe.apply(gray))
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(thresh)
    adaptive = cv2.adaptiveThreshold(gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
    results.append(adaptive)
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    results.append(cv2.filter2D(clahe.apply(gray), -1, kernel))
    return results

def read_id_card(frame, region):
    x1, y1, x2, y2 = region
    card = frame[y1:y2, x1:x2]
    if card.size == 0: return ""
    h, w = card.shape[:2]
    regions_to_try = [card, card[int(h*0.3):, :], card[int(h*0.5):, :]]
    best = ""
    for region_crop in regions_to_try:
        for processed in preprocess_for_ocr(region_crop):
            try:
                texts = reader.readtext(processed, detail=0, paragraph=True,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 /-")
                result = " ".join(texts).upper().strip()
                alpha_count = sum(c.isalpha() for c in result)
                best_alpha  = sum(c.isalpha() for c in best)
                if alpha_count > best_alpha:
                    best = result
            except: pass
    add_log(f"OCR raw: {best[:80]}")
    return best

def clean_ocr(text):
    import re
    cleaned = re.sub(r"[^A-Z0-9 /\-]", " ", text.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def fuzzy_match(word, text):
    if word in text: return True
    max_errors = 1 if len(word) <= 5 else 2
    for i in range(len(text) - len(word) + 1):
        chunk = text[i:i+len(word)]
        if sum(a != b for a, b in zip(word, chunk)) <= max_errors:
            return True
    return False

def smart_verify(student, ocr_text):
    import re
    cleaned = re.sub(r"[^A-Z0-9 /]", " ", ocr_text.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    add_log(f"OCR cleaned: {cleaned[:60]}")
    name_parts = [p for p in student["name"].upper().split() if len(p) > 2]
    reg_no = student["reg_no"].upper()
    name_ok = any(fuzzy_match(p, cleaned) for p in name_parts)
    reg_ok  = reg_no[-5:] in cleaned or reg_no in cleaned
    add_log(f"Verify: name={name_ok} reg={reg_ok}")
    return name_ok or reg_ok

def save_log(entry, step, status):
    now = datetime.now()
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([entry["name"], entry["reg_no"], entry["dept"],
                                 now.strftime("%d-%m-%Y"), now.strftime("%I:%M:%S %p"),
                                 step, status])
    add_log(f"{entry['name']} | {step} | {status}")

def draw_face_box(frame, x, y, w, h, lines, color):
    cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
    lh=26; top=max(y-lh*len(lines)-10,0)
    ov=frame.copy()
    cv2.rectangle(ov,(x,top),(x+w,y),color,cv2.FILLED)
    cv2.addWeighted(ov,0.85,frame,0.15,0,frame)
    for i,line in enumerate(lines):
        cv2.putText(frame,line,(x+6,top+lh*(i+1)),FONT,0.55,(255,255,255),2)

def draw_top_bar(frame, text, color=(0,255,255)):
    cv2.rectangle(frame,(0,0),(frame.shape[1],48),(20,20,20),-1)
    cv2.putText(frame,text,(10,32),FONT,0.8,color,2)

def draw_bottom_banner(frame, text, subtext, color):
    h,w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov,(0,h-110),(w,h),color,cv2.FILLED)
    cv2.addWeighted(ov,0.9,frame,0.1,0,frame)
    cv2.putText(frame,text,(30,h-65),FONT,1.1,(255,255,255),3)
    cv2.putText(frame,subtext,(30,h-20),FONT,0.7,(255,255,255),2)

def draw_student_panel(frame, entry):
    cv2.rectangle(frame,(0,50),(420,195),(20,20,20),-1)
    for i,(line,c) in enumerate([
        (f"Name : {entry['name']}",(0,255,100)),
        (f"Reg  : {entry['reg_no']}",(0,255,100)),
        (f"Dept : {entry['dept']}",(0,255,100)),
    ]):
        cv2.putText(frame,line,(10,80+i*38),FONT,0.68,c,2)

# ══════════════════════════════════════════════
#  CAMERA LOOP (background thread)
# ══════════════════════════════════════════════
def camera_loop():
    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cam.set(cv2.CAP_PROP_FPS, 30)

    if not cam.isOpened():
        add_log("ERROR: Cannot open webcam!")
        return

    add_log("Camera started.")
    s_set("status_msg", "Camera ready — look at camera")

    while True:
        ret, frame = cam.read()
        if not ret: continue

        with lock:
            state["frame_count"] += 1
            fc    = state["frame_count"]
            s     = state["app_state"]
            entry = state["confirmed_entry"]
            thr   = state["threshold"]

        display = frame.copy()
        now     = datetime.now()
        date_txt = now.strftime("%d-%m-%Y")
        time_txt = now.strftime("%I:%M:%S %p")

        cv2.putText(display, f"{date_txt}  {time_txt}",
                    (780,30), FONT, 0.55, (180,180,180), 1)

        # ── FACE ──
        if s == STATE_FACE:
            draw_top_bar(display, "Step 1 : Look at the camera")
            gray  = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
            results = []

            if len(faces) > 0 and fc % PROCESS_EVERY == 0:
                for i,(x,y,w,h) in enumerate(faces):
                    pad=int(w*0.15)
                    x1=max(0,x-pad); y1=max(0,y-pad)
                    x2=min(frame.shape[1],x+w+pad); y2=min(frame.shape[0],y+h+pad)
                    roi = cv2.resize(frame[y1:y2,x1:x2], (112,112))
                    try:
                        er = DeepFace.represent(img_path=roi, model_name=MODEL_NAME,
                                                detector_backend="skip", enforce_detection=False)
                        if er:
                            emb = np.array(er[0]["embedding"])
                            matched, conf = match_face(emb)
                            with lock:
                                if i not in state["histories"]:
                                    state["histories"][i] = deque(maxlen=SMOOTH_N)
                                state["histories"][i].append((matched, conf))
                                he = [r[0] for r in state["histories"][i] if r[0]]
                                hc = [r[1] for r in state["histories"][i]]
                            ac = int(sum(hc)/len(hc)) if hc else 0
                            if he:
                                nm=[e["name"] for e in he]
                                bn=max(set(nm),key=nm.count)
                                be=next(e for e in he if e["name"]==bn)
                                results.append((x,y,w,h,be,ac))
                            else:
                                results.append((x,y,w,h,None,ac))
                    except:
                        results.append((x,y,w,h,None,0))
                s_set("last_results", results)
            elif len(faces) > 0:
                results = s_get("last_results") or [(x,y,w,h,None,0) for (x,y,w,h) in faces]
            else:
                s_up({"histories":{}, "last_results":[]})

            for (x,y,w,h,matched,conf) in results:
                if matched:
                    draw_face_box(display,x,y,w,h,[
                        f"Name : {matched['name']}",
                        f"Reg  : {matched['reg_no']}",
                        f"Conf : {conf}%",
                    ], COLORS.get(matched["id"],(0,200,0)))
                    if conf >= int(thr*100):
                        s_up({"confirmed_entry":matched,"app_state":STATE_WEARING,
                               "frame_count":0,"wearing_frames":0,"not_wearing_frames":0})
                        add_log(f"Face matched: {matched['name']} ({conf}%)")
                else:
                    draw_face_box(display,x,y,w,h,[f"Unknown ({conf}%)"],COLORS[0])

        # ── WEARING ──
        elif s == STATE_WEARING:
            draw_top_bar(display,"Step 2 : Checking ID Card wearing...",(0,200,255))
            draw_student_panel(display, entry)

            id_box, proximity = detect_id_card(frame)
            with lock:
                if id_box:
                    x1,y1,x2,y2=id_box
                    cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,255),2)
                    cv2.putText(display,"ID Card Detected",(x1,y1-10),FONT,0.65,(0,255,255),2)
                    state["wearing_frames"]    += 1
                    state["not_wearing_frames"] = 0
                else:
                    state["not_wearing_frames"] += 1
                    state["wearing_frames"] = max(0, state["wearing_frames"]-1)
                wf  = state["wearing_frames"]
                nwf = state["not_wearing_frames"]
                ll  = state["last_logged"]

            prog = min(wf,15)
            cv2.rectangle(display,(10,200),(310,220),(50,50,50),-1)
            cv2.rectangle(display,(10,200),(10+int((prog/15)*300),220),(0,255,255),-1)
            cv2.putText(display,f"Detecting... {prog}/15",(10,240),FONT,0.6,(0,255,255),2)

            stamp = now.strftime("%d-%m-%Y %H:%M:%S")
            if wf >= 15:
                if stamp != ll:
                    save_log(entry,"ID_CARD_WEARING","WEARING")
                s_up({"wearing_status":"WEARING","app_state":STATE_VERIFY,
                       "id_stable":0,"ocr_done":False,"last_logged":stamp})
            elif nwf >= 20:
                if stamp != ll:
                    save_log(entry,"ID_CARD_WEARING","NOT WEARING")
                    s_set("last_logged", stamp)
                s_set("wearing_status","NOT WEARING")
                draw_bottom_banner(display,"ID Card NOT WEARING",
                    f"{entry['name']} | Click 'Skip to Verify' to continue",(0,80,180))

        # ── VERIFY ──
        elif s == STATE_VERIFY:
            draw_top_bar(display,"Step 3 : Hold ID Card close to camera")
            draw_student_panel(display, entry)
            id_box, proximity = detect_id_card(frame)

            with lock:
                ocr_done  = state["ocr_done"]
                id_stable = state["id_stable"]

            if id_box is None:
                cv2.putText(display,"No card — hold flat & close",
                            (10,display.shape[0]-20),FONT,0.65,(0,200,255),2)
                s_set("id_stable",0)
            elif proximity == "far":
                x1,y1,x2,y2=id_box
                cv2.rectangle(display,(x1,y1),(x2,y2),(0,140,255),2)
                cv2.putText(display,"Too far! Bring closer",(x1,y1-10),FONT,0.65,(0,140,255),2)
                s_set("id_stable",0)
            elif proximity == "close":
                x1,y1,x2,y2=id_box
                cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,0),3)
                cv2.putText(display,"Good! Hold steady...",(x1,y1-10),FONT,0.65,(0,255,0),2)
                with lock:
                    state["id_stable"] += 1
                    id_stable = state["id_stable"]
                prog=min(id_stable,20); bw=int((prog/20)*300)
                cv2.rectangle(display,(x1,y2+5),(x1+300,y2+22),(50,50,50),-1)
                cv2.rectangle(display,(x1,y2+5),(x1+bw,y2+22),(0,255,0),-1)
                cv2.putText(display,f"Reading {prog}/20...",(x1,y2+42),FONT,0.6,(0,255,0),2)

                if not ocr_done and id_stable >= 20:
                    add_log("Running OCR...")
                    ocr_text = read_id_card(frame, id_box)
                    add_log(f"OCR: {ocr_text[:60]}")
                    stamp = now.strftime("%d-%m-%Y %H:%M:%S")
                    if ocr_text.strip():
                        valid = smart_verify(entry, ocr_text)
                        save_log(entry,"ID_CARD_MATCH","VALID" if valid else "INVALID")
                        s_up({"is_valid":valid,"ocr_done":True,
                               "result_timer":180,"app_state":STATE_RESULT,
                               "last_logged":stamp})
                    else:
                        s_set("id_stable",15)
                        add_log("OCR empty, retrying...")

        # ── RESULT ──
        elif s == STATE_RESULT:
            draw_student_panel(display, entry)
            is_valid = s_get("is_valid")
            if is_valid:
                draw_bottom_banner(display,"VALID  —  STUDENT VERIFIED",
                    f"{entry['name']} | ID Card Matched!",(0,150,0))
            else:
                draw_bottom_banner(display,"INVALID  —  ID CARD MISMATCH",
                    f"{entry['name']} | ID Card Does Not Match!",(0,0,180))
            with lock:
                state["result_timer"] -= 1
                remaining = max(0, state["result_timer"]//30)
            cv2.putText(display,f"Auto reset in {remaining}s",
                        (10,display.shape[0]-125),FONT,0.6,(180,180,180),1)
            if remaining <= 0:
                reset_all()

        # Store JPEG for stream
        _, jpeg = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, 80])
        s_set("latest_frame", jpeg.tobytes())

    cam.release()

# Start camera thread immediately
t = threading.Thread(target=camera_loop, daemon=True)
t.start()

# ══════════════════════════════════════════════
#  FLASK APP
# ══════════════════════════════════════════════
app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Student Verification System</title>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#0d1117; color:#c9d1d9; font-family:'Segoe UI',sans-serif; }
  
  .header { background:#161b22; border-bottom:1px solid #30363d;
            padding:14px 28px; display:flex; align-items:center; gap:12px; }
  .header h1 { font-size:20px; color:#e6edf3; }
  .header span { font-size:13px; color:#8b949e; margin-left:auto; }

  .steps { display:flex; gap:10px; padding:14px 28px;
           background:#0d1117; border-bottom:1px solid #21262d; }
  .step { padding:5px 16px; border-radius:20px; font-size:13px;
          font-family:monospace; font-weight:600; }
  .step.active  { background:#1f6feb; color:white; }
  .step.done    { background:#238636; color:white; }
  .step.waiting { background:#21262d; color:#8b949e; }

  .main { display:flex; height:calc(100vh - 108px); }

  .cam-panel { flex:1; position:relative; background:#000; }
  .cam-panel img { width:100%; height:100%; object-fit:contain; }

  .side-panel { width:340px; background:#161b22; border-left:1px solid #30363d;
                display:flex; flex-direction:column; overflow:hidden; }

  .card { background:#0d1117; border:1px solid #30363d; border-radius:10px;
          padding:14px 16px; margin:12px 12px 0; }
  .card-title { font-size:11px; color:#8b949e; text-transform:uppercase;
                letter-spacing:.08em; margin-bottom:8px; }
  .card-name { font-size:17px; font-weight:700; color:#58a6ff; }
  .card-row { font-size:13px; color:#c9d1d9; margin-top:4px; }
  .card-row span { color:#8b949e; }

  .status-valid   { background:#1a4731; border:1px solid #238636;
                    border-radius:10px; padding:14px 16px; margin:10px 12px 0; }
  .status-invalid { background:#4a1218; border:1px solid #f85149;
                    border-radius:10px; padding:14px 16px; margin:10px 12px 0; }
  .status-warn    { background:#3d2b00; border:1px solid #e3b341;
                    border-radius:10px; padding:14px 16px; margin:10px 12px 0; }
  .status-idle    { background:#161b22; border:1px solid #30363d;
                    border-radius:10px; padding:14px 16px; margin:10px 12px 0; color:#8b949e; }
  .status-title { font-size:15px; font-weight:700; margin-bottom:4px; }
  .status-sub   { font-size:12px; color:#8b949e; }

  .btns { display:flex; gap:8px; padding:10px 12px; }
  .btn  { flex:1; padding:9px; border:none; border-radius:8px; cursor:pointer;
          font-size:13px; font-weight:600; transition:.15s; }
  .btn-red  { background:#da3633; color:white; }
  .btn-blue { background:#1f6feb; color:white; }
  .btn-red:hover  { background:#b91c1c; }
  .btn-blue:hover { background:#1558c0; }

  .threshold-row { padding:0 12px 8px; }
  .threshold-row label { font-size:12px; color:#8b949e; }
  .threshold-row input { width:100%; margin-top:4px; }
  .threshold-val { font-size:12px; color:#58a6ff; font-weight:700; }

  .log-box { flex:1; overflow-y:auto; padding:8px 12px; }
  .log-title { font-size:11px; color:#8b949e; text-transform:uppercase;
               letter-spacing:.08em; margin-bottom:6px; }
  .log-entry { font-family:monospace; font-size:11px; color:#8b949e;
               border-bottom:1px solid #21262d; padding:3px 0; }
</style>
</head>
<body>

<div class="header">
  <span>🎓</span>
  <h1>Student Verification System</h1>
  <span id="clock"></span>
</div>

<div class="steps">
  <div class="step" id="step-face">1 · FACE SCAN</div>
  <div class="step waiting" id="step-wearing">2 · ID WEARING</div>
  <div class="step waiting" id="step-verify">3 · OCR VERIFY</div>
  <div class="step waiting" id="step-result">✓ RESULT</div>
</div>

<div class="main">
  <div class="cam-panel">
    <img src="/video_feed" id="cam">
  </div>

  <div class="side-panel">
    <div id="student-card" class="card">
      <div class="card-title">Student Info</div>
      <div style="color:#8b949e;font-size:13px">Waiting for face detection...</div>
    </div>

    <div id="status-box" class="status-idle">
      <div class="status-title">👁 Look at the camera</div>
      <div class="status-sub">Step 1 of 3</div>
    </div>

    <div class="btns">
      <button class="btn btn-red" onclick="doReset()">🔄 Reset</button>
      <button class="btn btn-blue" onclick="doSkip()">⏩ Skip Wearing</button>
    </div>

    <div class="threshold-row">
      <label>Face Match Threshold: <span class="threshold-val" id="thr-val">0.40</span></label>
      <input type="range" min="30" max="70" value="40" step="1"
             oninput="setThreshold(this.value)">
    </div>

    <div class="log-box">
      <div class="log-title">Live Log</div>
      <div id="log-entries"></div>
    </div>

    <div style="padding:8px 12px 12px;border-top:1px solid #21262d;">
      <div style="font-size:11px;color:#8b949e;text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px;">Download CSV Logs</div>
      <div style="display:flex;gap:6px;align-items:center;">
        <select id="date-select" style="flex:1;background:#0d1117;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:6px 8px;font-size:12px;">
          <option value="">All dates</option>
        </select>
        <button onclick="downloadCSV()" style="background:#238636;color:white;border:none;border-radius:6px;padding:7px 12px;font-size:12px;cursor:pointer;font-weight:600;">⬇ Download</button>
      </div>
    </div>
  </div>
</div>

<script>
  function doReset() {
    fetch('/reset', {method:'POST'});
  }
  function doSkip() {
    fetch('/skip', {method:'POST'});
  }
  function setThreshold(val) {
    document.getElementById('thr-val').textContent = (val/100).toFixed(2);
    fetch('/threshold', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({value: val/100})});
  }

  // Clock
  function updateClock() {
    const now = new Date();
    document.getElementById('clock').textContent =
      now.toLocaleDateString('en-IN') + '  ' +
      now.toLocaleTimeString('en-IN');
  }
  setInterval(updateClock, 1000);
  updateClock();

  // Step badges
  const stepIds = {
    'FACE':    ['step-face'],
    'WEARING': ['step-face','step-wearing'],
    'VERIFY':  ['step-face','step-wearing','step-verify'],
    'RESULT':  ['step-face','step-wearing','step-verify','step-result'],
  };
  const allSteps = ['step-face','step-wearing','step-verify','step-result'];

  function updateSteps(appState) {
    const active = stepIds[appState] || ['step-face'];
    allSteps.forEach(id => {
      const el = document.getElementById(id);
      if (id === active[active.length-1]) {
        el.className = 'step active';
      } else if (active.includes(id)) {
        el.className = 'step done';
      } else {
        el.className = 'step waiting';
      }
    });
  }

  // Poll status
  function poll() {
    fetch('/status')
      .then(r => r.json())
      .then(d => {
        updateSteps(d.app_state);

        // Student card
        const sc = document.getElementById('student-card');
        if (d.confirmed_entry) {
          const e = d.confirmed_entry;
          sc.innerHTML = `
            <div class="card-title">Student Info</div>
            <div class="card-name">${e.name}</div>
            <div class="card-row"><span>Reg No &nbsp;</span>${e.reg_no}</div>
            <div class="card-row"><span>Dept &nbsp;&nbsp;&nbsp;</span>${e.dept}</div>`;
        } else {
          sc.innerHTML = `<div class="card-title">Student Info</div>
            <div style="color:#8b949e;font-size:13px">Waiting for face detection...</div>`;
        }

        // Status box
        const sb = document.getElementById('status-box');
        if (d.app_state === 'FACE') {
          sb.className = 'status-idle';
          sb.innerHTML = '<div class="status-title">👁 Look at the camera</div><div class="status-sub">Step 1 of 3</div>';
        } else if (d.app_state === 'WEARING') {
          sb.className = 'status-warn';
          sb.innerHTML = `<div class="status-title">🪪 Checking ID Card</div>
            <div class="status-sub">Progress: ${Math.min(d.wearing_frames,15)}/15 frames</div>`;
        } else if (d.app_state === 'VERIFY') {
          sb.className = 'status-warn';
          sb.innerHTML = `<div class="status-title">📷 Hold ID Card close</div>
            <div class="status-sub">OCR reading: ${Math.min(d.id_stable,20)}/20</div>`;
        } else if (d.app_state === 'RESULT') {
          if (d.is_valid) {
            sb.className = 'status-valid';
            sb.innerHTML = '<div class="status-title" style="color:#3fb950">✅ STUDENT VERIFIED</div><div class="status-sub">Face + ID Card matched!</div>';
          } else {
            sb.className = 'status-invalid';
            sb.innerHTML = '<div class="status-title" style="color:#f85149">❌ ID CARD MISMATCH</div><div class="status-sub">Face recognized but ID did not match.</div>';
          }
        }

        // Logs
        const logEl = document.getElementById('log-entries');
        logEl.innerHTML = d.logs.map(l =>
          `<div class="log-entry">${l}</div>`).join('');
      })
      .catch(() => {});
  }

  setInterval(poll, 400);
  poll();

  // Load dates for CSV dropdown
  function loadDates() {
    fetch('/dates').then(r => r.json()).then(d => {
      const sel = document.getElementById('date-select');
      sel.innerHTML = '<option value="">All dates</option>';
      d.dates.forEach(dt => {
        const opt = document.createElement('option');
        opt.value = dt; opt.textContent = dt;
        sel.appendChild(opt);
      });
    });
  }
  loadDates();
  setInterval(loadDates, 10000);

  function downloadCSV() {
    const date = document.getElementById('date-select').value;
    window.location.href = '/download_csv' + (date ? '?date=' + date : '');
  }
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(HTML)

def generate_frames():
    while True:
        frame = s_get("latest_frame")
        if frame:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    with lock:
        e = state["confirmed_entry"]
        # Only send plain-text fields — numpy arrays inside entry are NOT JSON serializable
        safe_entry = {"name": e["name"], "reg_no": e["reg_no"], "dept": e["dept"]} if e else None
        return jsonify({
            "app_state":       state["app_state"],
            "confirmed_entry": safe_entry,
            "is_valid":        bool(state["is_valid"]),
            "wearing_frames":  int(state["wearing_frames"]),
            "id_stable":       int(state["id_stable"]),
            "logs":            state["logs"][:20],
        })

@app.route('/reset', methods=['POST'])
def do_reset():
    reset_all()
    return jsonify({"ok": True})

@app.route('/skip', methods=['POST'])
def do_skip():
    with lock:
        if state["app_state"] == STATE_WEARING:
            state.update({"app_state":STATE_VERIFY,"id_stable":0,"ocr_done":False})
    add_log("Skipped wearing check.")
    return jsonify({"ok": True})

@app.route('/threshold', methods=['POST'])
def set_threshold():
    val = request.json.get("value", 0.40)
    s_set("threshold", float(val))
    return jsonify({"ok": True})

@app.route('/dates')
def get_dates():
    """Return list of unique dates in logs.csv"""
    if not os.path.exists(LOG_FILE):
        return jsonify({"dates": []})
    import csv as csv_mod
    dates = set()
    with open(LOG_FILE, newline='') as f:
        for row in csv_mod.DictReader(f):
            if 'Date' in row and row['Date']:
                dates.add(row['Date'])
    return jsonify({"dates": sorted(dates, reverse=True)})

@app.route('/download_csv')
def download_csv():
    """Download CSV filtered by date (or full if no date given)"""
    import csv as csv_mod
    from flask import Response as FR
    date_filter = request.args.get('date', '')
    if not os.path.exists(LOG_FILE):
        return "No logs yet.", 404
    import io
    out = io.StringIO()
    writer = csv_mod.writer(out)
    with open(LOG_FILE, newline='') as f:
        reader_csv = csv_mod.reader(f)
        header = next(reader_csv)
        writer.writerow(header)
        for row in reader_csv:
            if not date_filter or (len(row) > 3 and row[3] == date_filter):
                writer.writerow(row)
    fname = f"logs_{date_filter or 'all'}.csv"
    return FR(out.getvalue(), mimetype='text/csv',
              headers={"Content-Disposition": f"attachment; filename={fname}"})

if __name__ == '__main__':
    print("\n✅ Open browser → http://localhost:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)