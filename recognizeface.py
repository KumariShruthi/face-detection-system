import cv2
import numpy as np
import pickle
import os
import csv
import re
from datetime import datetime
from collections import deque
from deepface import DeepFace
from ultralytics import YOLO
import easyocr

# ── SETTINGS ──
DB_FILE         = "face_db.pkl"
MODEL_NAME      = "SFace"
THRESHOLD       = 0.40
SMOOTH_N        = 5
LOG_FILE        = "logs.csv"
PROCESS_EVERY   = 3
ID_CARD_CLASS   = 6
MIN_CARD_WIDTH  = 200
MIN_CARD_HEIGHT = 120
FONT            = cv2.FONT_HERSHEY_SIMPLEX

COLORS = {
    1: (50,  210,  50),
    2: (0,   165, 255),
    3: (255, 200,   0),
    4: (180,  50, 255),
    0: (80,   80,  80),
}

# ── STATES ──
STATE_FACE     = "FACE"      # Step 1: detect face
STATE_WEARING  = "WEARING"   # Step 2: check id card wearing
STATE_VERIFY   = "VERIFY"    # Step 3: hold card close + OCR match
STATE_RESULT   = "RESULT"    # Show final result

# ── LOAD DATABASE ──
if not os.path.exists(DB_FILE):
    print("face_db.pkl not found. Run database.py first.")
    exit()
with open(DB_FILE, "rb") as f:
    database = pickle.load(f)
print("Loaded Students:")
for e in database:
    print(f"  {e['name']} - {e['reg_no']}")

# ── LOAD MODELS ──
print("\nLoading Face Model...")
dummy = np.zeros((112, 112, 3), dtype=np.uint8)
DeepFace.represent(img_path=dummy, model_name=MODEL_NAME,
                   detector_backend="skip", enforce_detection=False)
print("Face Model Ready!")

print("Loading ID Card YOLO Model...")
id_model = YOLO(r"C:\Users\shrut\OneDrive\เอกสาร\face_recognition_project\best (1).pt")
print("YOLO Ready!")

print("Loading OCR...")
reader = easyocr.Reader(['en'], gpu=False)
print("OCR Ready!\n")

# ── LOG FILE ──
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow([
            "Name", "RegNo", "Dept", "Date", "Time", "Step", "Status"
        ])

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ── HELPER FUNCTIONS ──
def cosine_sim(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)

def match_face(emb):
    best_entry, best_sim = None, -1
    for entry in database:
        sim = cosine_sim(emb, entry["mean_emb"])
        if sim > best_sim:
            best_sim = sim
            best_entry = entry
    if best_sim >= THRESHOLD:
        return best_entry, int(best_sim * 100)
    return None, int(best_sim * 100)

def detect_id_card(frame):
    """Detect id card anywhere in frame — neck or close"""
    res = id_model(frame, verbose=False)[0]
    best_conf, best_box = 0, None
    for box in res.boxes:
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        if cls == ID_CARD_CLASS and conf > 0.25 and conf > best_conf:
            best_conf = conf
            best_box  = tuple(map(int, box.xyxy[0]))
    if best_box:
        x1, y1, x2, y2 = best_box
        w = x2 - x1
        h = y2 - y1
        if w >= MIN_CARD_WIDTH and h >= MIN_CARD_HEIGHT:
            return best_box, "close"
        else:
            return best_box, "far"
    return None, None

def read_id_card(frame, region):
    x1, y1, x2, y2 = region
    card = frame[y1:y2, x1:x2]
    if card.size == 0:
        return ""
    h, w = card.shape[:2]
    best_text = ""
    crops = [
        card,
        card[int(h*0.35):int(h*0.75), :],
        card[int(h*0.35):h, :],
    ]
    for crop in crops:
        for scale in [2.0, 3.0]:
            try:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
                _, thresh = cv2.threshold(gray, 0, 255,
                                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                texts = reader.readtext(thresh, detail=0, paragraph=False)
                result = " ".join(texts).upper()
                if len(result) > len(best_text):
                    best_text = result
            except:
                pass
    print(f"[OCR] {best_text}")
    return best_text

def fuzzy_match(word, text):
    if word in text:
        return True
    for i in range(len(text) - len(word) + 1):
        chunk = text[i:i + len(word)]
        matches = sum(a == b for a, b in zip(word, chunk))
        if matches >= len(word) * 0.70:
            return True
    return False

def smart_verify(student, ocr_text):
    ocr_upper = ocr_text.upper()
    name_parts = [p for p in student["name"].upper().split() if len(p) > 2]
    name_matches = [fuzzy_match(p, ocr_upper) for p in name_parts]
    final_ok = any(name_matches)
    print(f"[VERIFY] parts={name_parts} matches={name_matches} final={final_ok}")
    return final_ok

def save_log(entry, step, status, date_txt, time_txt):
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow([
            entry["name"], entry["reg_no"], entry["dept"],
            date_txt, time_txt, step, status
        ])
    print(f"[LOG] {entry['name']} | {step} | {status}")

def draw_face_box(frame, x, y, w, h, lines, color):
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    lh  = 26
    top = max(y - lh*len(lines) - 10, 0)
    ov  = frame.copy()
    cv2.rectangle(ov, (x, top), (x+w, y), color, cv2.FILLED)
    cv2.addWeighted(ov, 0.85, frame, 0.15, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x+6, top+lh*(i+1)),
                    FONT, 0.55, (255,255,255), 2)

def draw_top_bar(frame, text, color=(0,255,255)):
    cv2.rectangle(frame, (0,0), (frame.shape[1], 48), (20,20,20), -1)
    cv2.putText(frame, text, (10, 32), FONT, 0.8, color, 2)

def draw_bottom_banner(frame, text, subtext, color):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, h-110), (w, h), color, cv2.FILLED)
    cv2.addWeighted(ov, 0.9, frame, 0.1, 0, frame)
    cv2.putText(frame, text,    (30, h-65), FONT, 1.1, (255,255,255), 3)
    cv2.putText(frame, subtext, (30, h-20), FONT, 0.7, (255,255,255), 2)

def draw_student_panel(frame, entry):
    cv2.rectangle(frame, (0,50), (420,195), (20,20,20), -1)
    lines = [
        (f"Name : {entry['name']}", (0,255,100)),
        (f"Reg  : {entry['reg_no']}", (0,255,100)),
        (f"Dept : {entry['dept']}", (0,255,100)),
    ]
    for i, (line, c) in enumerate(lines):
        cv2.putText(frame, line, (10, 80+i*38), FONT, 0.68, c, 2)

# ── CAMERA ──
cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cam.set(cv2.CAP_PROP_FPS, 30)
if not cam.isOpened():
    print("Cannot open webcam.")
    exit()

print("Camera Started!")
print("Controls: Q=Quit | R=Reset | SPACE=Continue to verify\n")

# ── STATE VARIABLES ──
state           = STATE_FACE
frame_count     = 0
histories       = {}
last_results    = []
confirmed_entry = None
wearing_status  = None     # "WEARING" or "NOT WEARING"
is_valid        = False
result_timer    = 0
last_logged     = ""
ocr_done        = False
id_stable       = 0
wearing_frames  = 0        # how many frames id card detected on neck
not_wearing_frames = 0

def reset_all():
    global state, frame_count, histories, last_results
    global confirmed_entry, wearing_status, is_valid
    global result_timer, last_logged, ocr_done, id_stable
    global wearing_frames, not_wearing_frames
    state              = STATE_FACE
    frame_count        = 0
    histories          = {}
    last_results       = []
    confirmed_entry    = None
    wearing_status     = None
    is_valid           = False
    result_timer       = 0
    ocr_done           = False
    id_stable          = 0
    wearing_frames     = 0
    not_wearing_frames = 0

# ── MAIN LOOP ──
while True:
    ret, frame = cam.read()
    if not ret:
        continue

    frame_count += 1
    display = frame.copy()
    now      = datetime.now()
    date_txt = now.strftime("%d-%m-%Y")
    time_txt = now.strftime("%I:%M:%S %p")

    # Clock
    cv2.putText(display, f"{date_txt}  {time_txt}",
                (820, 32), FONT, 0.65, (255,255,255), 2)

    # ════════════════════════════════
    #  STATE 1: FACE DETECTION
    # ════════════════════════════════
    if state == STATE_FACE:
        draw_top_bar(display, "Step 1 : Look at the camera for face detection")

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80,80))
        results = []

        if len(faces) > 0 and frame_count % PROCESS_EVERY == 0:
            for i, (x, y, w, h) in enumerate(faces):
                pad = int(w*0.15)
                x1=max(0,x-pad); y1=max(0,y-pad)
                x2=min(frame.shape[1],x+w+pad)
                y2=min(frame.shape[0],y+h+pad)
                roi = cv2.resize(frame[y1:y2,x1:x2], (112,112))
                try:
                    er = DeepFace.represent(img_path=roi, model_name=MODEL_NAME,
                                            detector_backend="skip",
                                            enforce_detection=False)
                    if er:
                        emb = np.array(er[0]["embedding"])
                        entry, conf = match_face(emb)
                        if i not in histories:
                            histories[i] = deque(maxlen=SMOOTH_N)
                        histories[i].append((entry, conf))
                        he = [h[0] for h in histories[i] if h[0]]
                        hc = [h[1] for h in histories[i]]
                        ac = int(sum(hc)/len(hc)) if hc else 0
                        if he:
                            nm = [e["name"] for e in he]
                            bn = max(set(nm), key=nm.count)
                            be = next(e for e in he if e["name"]==bn)
                            results.append((x,y,w,h,be,ac))
                        else:
                            results.append((x,y,w,h,None,ac))
                except:
                    results.append((x,y,w,h,None,0))
            last_results = results
        elif len(faces) > 0:
            results = last_results if last_results else [
                (x,y,w,h,None,0) for (x,y,w,h) in faces]
        else:
            histories={}; last_results=[]

        for (x,y,w,h,entry,conf) in results:
            if entry:
                color = COLORS.get(entry["id"], (0,200,0))
                draw_face_box(display, x, y, w, h, [
                    f"Name : {entry['name']}",
                    f"Reg  : {entry['reg_no']}",
                    f"Dept : {entry['dept']}",
                    f"Conf : {conf}%",
                ], color)
                # Face confirmed → go to wearing check
                if conf >= int(THRESHOLD*100):
                    confirmed_entry = entry
                    state = STATE_WEARING
                    frame_count = 0
                    wearing_frames = 0
                    not_wearing_frames = 0
            else:
                draw_face_box(display,x,y,w,h,
                              [f"Unknown ({conf}%)"],COLORS[0])

    # ════════════════════════════════
    #  STATE 2: ID CARD WEARING CHECK
    # ════════════════════════════════
    elif state == STATE_WEARING:
        draw_top_bar(display,
            "Step 2 : Checking if ID Card is being worn...",
            color=(0,200,255))
        draw_student_panel(display, confirmed_entry)

        id_box, proximity = detect_id_card(frame)

        if id_box:
            x1,y1,x2,y2 = id_box
            cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,255),2)
            cv2.putText(display, "ID Card Detected",
                        (x1, y1-10), FONT, 0.65, (0,255,255), 2)
            wearing_frames += 1
            not_wearing_frames = 0
        else:
            not_wearing_frames += 1
            wearing_frames = max(0, wearing_frames-1)

        # Need 15 consistent frames to confirm
        if wearing_frames >= 15:
            wearing_status = "WEARING"
            stamp = now.strftime("%d-%m-%Y %H:%M:%S")
            if stamp != last_logged:
                save_log(confirmed_entry, "ID_CARD_WEARING",
                         "WEARING", date_txt, time_txt)
                last_logged = stamp
            state = STATE_VERIFY
            id_stable = 0
            ocr_done  = False

        elif not_wearing_frames >= 20:
            wearing_status = "NOT WEARING"
            stamp = now.strftime("%d-%m-%Y %H:%M:%S")
            if stamp != last_logged:
                save_log(confirmed_entry, "ID_CARD_WEARING",
                         "NOT WEARING", date_txt, time_txt)
                last_logged = stamp
            # Show not wearing result
            draw_bottom_banner(display,
                f"ID Card NOT WEARING — {confirmed_entry['name']}",
                "Student is not wearing ID card! Press SPACE to still verify or R to reset",
                (0, 80, 180))

        # Show wearing progress
        prog = min(wearing_frames, 15)
        cv2.rectangle(display,(10,200),(310,220),(50,50,50),-1)
        cv2.rectangle(display,(10,200),(10+int((prog/15)*300),220),(0,255,255),-1)
        cv2.putText(display, f"Detecting... {prog}/15",
                    (10,240), FONT, 0.6, (0,255,255), 2)

        if wearing_status == "NOT WEARING":
            draw_bottom_banner(display,
                "ID Card NOT WEARING",
                f"{confirmed_entry['name']} | Press SPACE to verify card | R to reset",
                (0, 80, 180))

    # ════════════════════════════════
    #  STATE 3: HOLD CARD + OCR VERIFY
    # ════════════════════════════════
    elif state == STATE_VERIFY:
        draw_top_bar(display,
            "Step 3 : Hold ID Card close to camera for verification",
            color=(0,255,255))
        draw_student_panel(display, confirmed_entry)

        id_box, proximity = detect_id_card(frame)

        if id_box is None:
            cv2.putText(display,
                "No card detected — hold card flat and close",
                (10, display.shape[0]-20), FONT, 0.65, (0,200,255), 2)
            id_stable = 0

        elif proximity == "far":
            x1,y1,x2,y2 = id_box
            cv2.rectangle(display,(x1,y1),(x2,y2),(0,140,255),2)
            cv2.putText(display, "Too far! Bring card closer",
                        (x1, y1-10), FONT, 0.65, (0,140,255), 2)
            id_stable = 0

        elif proximity == "close":
            x1,y1,x2,y2 = id_box
            cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,0),3)
            cv2.putText(display, "Good! Hold steady...",
                        (x1, y1-10), FONT, 0.65, (0,255,0), 2)
            id_stable += 1

            # Progress bar
            prog = min(id_stable, 20)
            bw   = int((prog/20)*300)
            cv2.rectangle(display,(x1,y2+5),(x1+300,y2+22),(50,50,50),-1)
            cv2.rectangle(display,(x1,y2+5),(x1+bw,y2+22),(0,255,0),-1)
            cv2.putText(display, f"Reading {prog}/20...",
                        (x1, y2+42), FONT, 0.6, (0,255,0), 2)

            if not ocr_done and id_stable >= 20:
                ocr_text = read_id_card(frame, id_box)
                stamp    = now.strftime("%d-%m-%Y %H:%M:%S")

                if ocr_text.strip():
                    is_valid   = smart_verify(confirmed_entry, ocr_text)
                    status_str = "VALID" if is_valid else "INVALID"

                    save_log(confirmed_entry, "ID_CARD_MATCH",
                             status_str, date_txt, time_txt)
                    last_logged = stamp

                    ocr_done     = True
                    result_timer = 180
                    state        = STATE_RESULT
                else:
                    id_stable = 15
                    print("[OCR] Empty, retrying...")

    # ════════════════════════════════
    #  STATE 4: SHOW FINAL RESULT
    # ════════════════════════════════
    elif state == STATE_RESULT:
        draw_student_panel(display, confirmed_entry)

        if is_valid:
            draw_bottom_banner(display,
                "VALID  -  STUDENT VERIFIED",
                f"{confirmed_entry['name']} | ID Card Matched!",
                (0, 150, 0))
        else:
            draw_bottom_banner(display,
                "INVALID  -  ID CARD MISMATCH",
                f"{confirmed_entry['name']} | ID Card Does Not Match!",
                (0, 0, 180))

        result_timer -= 1
        remaining = max(0, result_timer//30)
        cv2.putText(display,
                    f"Auto reset in {remaining}s  |  R = Reset now",
                    (10, display.shape[0]-125), FONT, 0.6, (180,180,180), 1)

        if result_timer <= 0:
            reset_all()

    # ── SHOW FRAME ──
    cv2.imshow("Student Verification System", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        reset_all()
        print("[RESET]")
    elif key == ord(' '):
        # SPACE — skip wearing check and go straight to verify
        if state == STATE_WEARING:
            state     = STATE_VERIFY
            id_stable = 0
            ocr_done  = False
            print("[SPACE] Moving to ID card verification...")

cam.release()
cv2.destroyAllWindows()
print("Done.")