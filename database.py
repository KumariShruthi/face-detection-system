import os
import pickle
import numpy as np
import cv2
from deepface import DeepFace

STUDENTS = {
    1: {
        "name":   "KUMARI SHRUTHI",
        "reg_no": "KUB23BCA025",
        "dept":   "BCA",
        "folder": r"C:\Users\shrut\OneDrive\Desktop\face_recognition_project\faces\1KU23BCA025_shruthi"
    },
    2: {
        "name":   "MAYURI",
        "reg_no": "KUB23BCA030",
        "dept":   "BCA",
        "folder": r"C:\Users\shrut\OneDrive\Desktop\face_recognition_project\faces\1KU23BCA030_mayuri"
    },
    3: {
        "name":   "DEEPA",
        "reg_no": "KUB23BCA011",
        "dept":   "BCA",
        "folder": r"C:\Users\shrut\OneDrive\Desktop\face_recognition_project\faces\1KU23BCA011_deepa"
    },
    4: {
        "name":   "K HARI KRUPA",
        "reg_no": "KUB23BCA016",
        "dept":   "BCA",
        "folder": r"C:\Users\shrut\OneDrive\Desktop\face_recognition_project\faces\1KU23BCA016_harikrupa"
    },
}


MODEL_NAME = "SFace"
DB_FILE    = "face_db.pkl"
VALID_EXT  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def get_face_crop(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.05, minNeighbors=3, minSize=(30,30)
    )
    if len(faces) == 0:
        return cv2.resize(img, (112, 112))
    (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    pad = int(w * 0.1)
    x1  = max(0, x-pad)
    y1  = max(0, y-pad)
    x2  = min(img.shape[1], x+w+pad)
    y2  = min(img.shape[0], y+h+pad)
    crop = img[y1:y2, x1:x2]
    return cv2.resize(crop, (112, 112))

print("=" * 60)
print("  DEEPFACE DATABASE BUILDER  (SFace Model)")
print("=" * 60)

print("\n⏳  Warming up SFace model ...")
try:
    dummy = np.zeros((112,112,3), dtype=np.uint8)
    DeepFace.represent(
        img_path          = dummy,
        model_name        = MODEL_NAME,
        detector_backend  = "skip",
        enforce_detection = False
    )
    print("✅  Model ready!\n")
except Exception as e:
    print(f"  Note: {e}\n")

database = []

for sid, info in STUDENTS.items():
    folder = info["folder"]
    name   = info["name"]

    print(f"[{sid}] Processing {name} ({info['reg_no']}) ...")

    if not os.path.exists(folder):
        print(f"  ⚠  Folder not found: {folder}\n")
        continue

    files = [f for f in os.listdir(folder)
             if os.path.splitext(f)[1].lower() in VALID_EXT]

    if not files:
        print(f"  ⚠  No images found!\n")
        continue

    print(f"  Found {len(files)} images ...")

    embeddings = []
    skipped    = 0

    for fname in files:
        face = get_face_crop(os.path.join(folder, fname))
        if face is None:
            skipped += 1
            continue
        try:
            result = DeepFace.represent(
                img_path          = face,
                model_name        = MODEL_NAME,
                detector_backend  = "skip",
                enforce_detection = False
            )
            if result and len(result) > 0:
                emb = np.array(result[0]["embedding"])
                embeddings.append(emb)
        except Exception:
            skipped += 1

    if embeddings:
        mean_emb = np.mean(embeddings, axis=0)
        database.append({
            "id":       sid,
            "name":     info["name"],
            "reg_no":   info["reg_no"],
            "dept":     info["dept"],
            "mean_emb": mean_emb,
            "all_embs": embeddings,
        })
        print(f"  ✔  {len(embeddings)} embeddings  ({skipped} skipped)\n")
    else:
        print(f"  ⚠  No embeddings for {name}\n")

with open(DB_FILE, "wb") as f:
    pickle.dump(database, f)

print(f"✅  Database saved → {DB_FILE}")
print(f"    {len(database)} students registered.")
print("    Now run:  python recognizeface.py")

