from fastapi import FastAPI, File, UploadFile, Form
from ultralytics import YOLO

import numpy as np
import cv2
import mysql.connector
import json
import os
import pytz

from datetime import datetime

app = FastAPI()

# =========================
# MODEL
# =========================

model = YOLO("best.pt")

LABEL_MAP = {
    "0": "ayam"
}

# =========================
# STORAGE
# =========================

BASE_PATH = "/app/storage"

DETECTIONS_FOLDER = os.path.join(
    BASE_PATH,
    "detections"
)

os.makedirs(DETECTIONS_FOLDER, exist_ok=True)

print("SAVE DIR:", DETECTIONS_FOLDER)

# =========================
# DATABASE
# =========================

def connect_db():

    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),
        port=int(os.getenv("DB_PORT", 3306))
    )

# =========================
# ROUTE
# =========================

@app.get("/")
def home():

    return {
        "status": "RUNNING"
    }

@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    kandang_id: int = Form(...),
    device_id: int = Form(...)
):

    db = None
    cursor = None

    try:

        jakarta = pytz.timezone("Asia/Jakarta")

        now_ts = datetime.now(jakarta)

        contents = await file.read()

        print("=== REQUEST MASUK ===")
        print("File size:", len(contents))
        print("Kandang:", kandang_id)
        print("Device:", device_id)

        # =========================
        # DECODE IMAGE
        # =========================

        nparr = np.frombuffer(
            contents,
            np.uint8
        )

        img = cv2.imdecode(
            nparr,
            cv2.IMREAD_COLOR
        )

        if img is None:

            return {
                "status": "error",
                "message": "Gagal decode gambar"
            }

        # =========================
        # YOLO DETECTION
        # =========================

        results = model(
            img,
            conf=0.25
        )

        objects = []

        boxes_data = []

        ayam_detected = False

        max_confidence = 0

        for r in results:

            if r.boxes is None:
                continue

            for box in r.boxes:

                cls = int(box.cls[0])

                conf = float(box.conf[0])

                label = str(
                    model.names[cls]
                )

                label = LABEL_MAP.get(
                    label,
                    label
                )

                xyxy = box.xyxy[0].tolist()

                objects.append({
                    "label": label,
                    "confidence": round(conf, 3)
                })

                boxes_data.append({
                    "label": label,
                    "confidence": round(conf, 3),
                    "box": xyxy
                })

                if (
                    label == "ayam"
                    and conf > 0.5
                ):

                    ayam_detected = True

                max_confidence = max(
                    max_confidence,
                    conf
                )

        # =========================
        # JIKA TIDAK ADA DETEKSI
        # =========================

        if len(objects) == 0:

            objects.append({
                "label": "tidak_ada",
                "confidence": 0
            })

        print("OBJECTS:", objects)

        # =========================
        # DRAW RESULT
        # =========================

        annotated = results[0].plot()

        filename = (
            now_ts.strftime("%Y%m%d_%H%M%S")
            + ".jpg"
        )

        filepath = os.path.join(
            DETECTIONS_FOLDER,
            filename
        )

        success = cv2.imwrite(
            filepath,
            annotated
        )

        print("SAVE PATH:", filepath)
        print("SAVE SUCCESS:", success)

        if not success:

            return {
                "status": "error",
                "message": "Gagal simpan gambar"
            }

        image_path = f"detections/{filename}"

        # =========================
        # SAVE DATABASE
        # =========================

        db = connect_db()

        cursor = db.cursor()

        sql = """
        INSERT INTO deteksis
        (
            kandang_id,
            device_id,
            objects,
            confidence,
            is_valid,
            image,
            boxes,
            created_at,
            updated_at
        )
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """

        values = (
            kandang_id,
            device_id,
            json.dumps(objects),
            round(max_confidence, 3),
            ayam_detected,
            image_path,
            json.dumps(boxes_data),
            now_ts,
            now_ts
        )

        cursor.execute(sql, values)

        db.commit()

        print("=== DATA BERHASIL DISIMPAN ===")

        # =========================
        # RESPONSE
        # =========================

        return {
            "status": "success",
            "ayam": ayam_detected,
            "confidence": round(max_confidence, 3),
            "objects": objects,
            "image": image_path
        }

    except Exception as e:

        print("ERROR:", str(e))

        return {
            "status": "error",
            "message": str(e)
        }

    finally:

        if cursor:
            cursor.close()

        if db:
            db.close()