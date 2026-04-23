from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
from PIL import Image
import gdown, io, os, base64

app = FastAPI(title="Validacion Fotos API - Manguera Funda Sellada")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH     = "model/best.pt"
DRIVE_ID       = "1M6GnsAqOma8JzK5KkhhYugT_lXPsdc7M"
CONF_THRESHOLD = 0.40

if not os.path.exists(MODEL_PATH):
    os.makedirs("model", exist_ok=True)
    print("Descargando modelo desde Google Drive...")
    gdown.download(
        f"https://drive.google.com/uc?id={DRIVE_ID}",
        MODEL_PATH,
        quiet=False
    )
    print("Modelo descargado.")

model = YOLO(MODEL_PATH)
model.overrides['imgsz']  = 640
model.overrides['conf']   = CONF_THRESHOLD
model.overrides['device'] = 'cpu'
print(f"Modelo Manguera Funda Sellada listo. Clases: {model.names}")


class DetectarRequest(BaseModel):
    image_base64: str
    confianza: float = CONF_THRESHOLD


@app.api_route("/", methods=["GET", "HEAD"])
def health(request: Request):
    if request.method == "HEAD":
        return Response(status_code=200)
    return JSONResponse({
        "status":  "ok",
        "modelo":  "manguera-funda-sellada",
        "clases":  model.names
    })


@app.post("/detectar")
async def detectar(req: DetectarRequest):
    contents = base64.b64decode(req.image_base64)
    image    = Image.open(io.BytesIO(contents)).convert("RGB").resize((640, 640))
    results  = model(image, imgsz=640, verbose=False)

    todas_detecciones = []
    clases_detectadas = []

    for r in results:
        for box in r.boxes:
            class_id     = int(box.cls)
            confianza    = round(float(box.conf), 3)
            clase_nombre = model.names.get(class_id, f"clase_{class_id}")
            bbox         = [round(c, 1) for c in box.xyxy[0].tolist()]

            if confianza >= req.confianza:
                todas_detecciones.append({
                    "clase":         clase_nombre,
                    "confianza":     confianza,
                    "confianza_pct": f"{round(confianza * 100)}%",
                    "bbox":          bbox
                })
                if clase_nombre not in clases_detectadas:
                    clases_detectadas.append(clase_nombre)

    aprobada = len(todas_detecciones) > 0

    motivo = (
        f"Manguera funda sellada detectada correctamente: {', '.join(clases_detectadas)}"
        if aprobada else
        "No se detectó la manguera funda sellada. Asegúrate que sea visible y correctamente instalada."
    )

    return JSONResponse({
        "aprobada":         aprobada,
        "total":            len(todas_detecciones),
        "clases":           clases_detectadas,
        "motivo":           motivo,
        "confianza_minima": req.confianza,
        "detecciones":      todas_detecciones
    })
