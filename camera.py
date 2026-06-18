import os
import ctypes

# Fix zbar library path on macOS (Homebrew)
os.environ.setdefault('DYLD_LIBRARY_PATH', '/opt/homebrew/lib')
try:
    ctypes.CDLL('/opt/homebrew/lib/libzbar.dylib')
except OSError:
    pass

import cv2
from pyzbar.pyzbar import decode
import time
import json
import threading
import asyncio
import websockets
from flask import Flask, Response
import serial
import serial.tools.list_ports

# CONFIGURATION
FLASK_PORT   = 5000
WS_PORT      = 8765
CAMERA_INDEX = 0

# Ports fixes
FLASK_PORT = 5000
WS_PORT    = 8765
# ==========================================
# 1. ÉTAT GLOBAL PARTAGÉ (thread-safe)
# ==========================================
telemetry = {
    "offset":     0,
    "qr_data":    None,
    "latency_ms": 0.0
}
telemetry_lock = threading.Lock()

# Ensemble des clients WebSocket connectés
ws_clients = set()

# ==========================================
# 1.5 COMMUNICATION ARDUINO (SERIAL)
# ==========================================
arduino_serial = None

def connect_arduino():
    global arduino_serial
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if "usbmodem" in p.device or "usbserial" in p.device or "CH340" in p.description or "Arduino" in p.description:
            try:
                arduino_serial = serial.Serial(p.device, 115200, timeout=0.1)
                print(f"[SERIAL] ✓ Connecté à l'Arduino sur {p.device}")
                return
            except Exception as e:
                print(f"[SERIAL] Erreur de connexion sur {p.device}: {e}")
    print("[SERIAL] ⚠ Aucun Arduino trouvé. Le système fonctionnera en mode simulation (sans contrôle matériel).")

connect_arduino()

def send_to_arduino(offset, qr_data):
    """Envoie l'offset et les commandes QR via le port série vers l'Arduino."""
    if arduino_serial and arduino_serial.is_open:
        try:
            # Envoi de l'offset (ex: "O:15\n")
            cmd = f"O:{int(offset)}\n"
            
            # Si on détecte un QR code, on envoie aussi la commande (ex: "Q:STOP\n")
            if qr_data:
                cmd += f"Q:{qr_data}\n"
            
            arduino_serial.write(cmd.encode('utf-8'))
        except Exception as e:
            print(f"[SERIAL] ⚠ Erreur d'écriture série: {e}")

# ==========================================
# 2. TRAITEMENT VISION (Backend Core)
# ==========================================
def process_vision_pipeline(frame):
    """
    Traitement visuel global : détection de ligne + lecture QR Code
    Retourne: (frame annoté, offset_px, qr_payload)
    """
    h, w = frame.shape[:2]

    # Zone d'intérêt : image complète (Caméra vue de haut)
    roi_top = 0
    roi = frame

    # Conversion couleur + réduction de bruit
    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Seuillage pour détecter la ligne blanche
    _, thresh = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)
    edges     = cv2.Canny(thresh, 50, 150)

    # Extraction des lignes via Hough Transform
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60,
                             minLineLength=60, maxLineGap=25)

    offset_px = 0
    center_x  = w // 2

    if lines is not None:
        left_lines, right_lines = [], []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 != x1:
                slope = (y2 - y1) / (x2 - x1)
                if slope < -0.3:
                    left_lines.extend([x1, x2])
                elif slope > 0.3:
                    right_lines.extend([x1, x2])
            cv2.line(roi, (x1, y1), (x2, y2), (0, 0, 255), 2)

        avg_left  = int(np.mean(left_lines))  if left_lines  else 0
        avg_right = int(np.mean(right_lines)) if right_lines else w

        if not left_lines and right_lines:
            path_center = avg_right - 100
        elif not right_lines and left_lines:
            path_center = avg_left + 100
        else:
            path_center = (avg_left + avg_right) // 2

        offset_px = path_center - center_x

        roi_center_y = int((h - roi_top) / 2)
        cv2.circle(roi, (path_center, roi_center_y), 8, (0, 255, 0), -1)
        cv2.circle(roi, (center_x,    roi_center_y), 8, (255, 0, 0), -1)
        cv2.line(roi, (center_x, roi_center_y),
                      (path_center, roi_center_y), (0, 255, 255), 2)
                      
        # ALARME SI LA CAMÉRA S'ÉLOIGNE TROP DU CENTRE (Dérive > 25% de l'image)
        max_drift = int(w * 0.25)
        if abs(offset_px) > max_drift:
            cv2.putText(frame, "!!! ALARME: HORS TRAJECTOIRE !!!", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

    # Lecture QR Codes (Améliorée pour plus de robustesse)
    qr_payload = None
    
    # Méthode 1: pyzbar sur l'image en niveaux de gris (meilleur contraste)
    barcodes = decode(gray)
    for barcode in barcodes:
        qr_payload = barcode.data.decode('utf-8')
        
    # Méthode 2: Fallback sur le détecteur natif OpenCV si pyzbar échoue
    if not qr_payload:
        detector = cv2.QRCodeDetector()
        data, bbox, _ = detector.detectAndDecode(gray)
        if data:
            qr_payload = data

    # Dessiner la détection si trouvée
    if qr_payload:
        cv2.putText(roi, f"QR: {qr_payload}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        # Note: qr_x, qr_y are not defined here without a explicit barcode rect loop, 
        # but kept consistent with existing structure logic requirements
        cv2.putText(frame, f"ERP: {qr_payload}",
                    (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

    # Affichage OSD sur le flux vidéo
    cv2.putText(frame, f"Offset: {offset_px:+d} px",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    if qr_payload:
        cv2.putText(frame, f"QR: {qr_payload}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)

    return frame, offset_px, qr_payload


# ==========================================
# 3. THREAD : CAPTURE CAMÉRA + TRAITEMENT
# ==========================================
latest_frame_jpg = None
frame_lock = threading.Lock()

def camera_thread():
    """
    Thread de capture caméra avec reconnexion automatique.
    Si la caméra se déconnecte, il attend et réessaie sans arrêter le serveur.
    """
    global latest_frame_jpg
    RECONNECT_DELAY   = 3     # secondes entre chaque tentative de reconnexion
    MAX_FAIL_FRAMES   = 30    # nombre d'images ratées avant de considérer la caméra déconnectée

    while True:   # boucle externe : reconnexion infinie
        print(f"[CAM] Tentative d'ouverture de la caméra (index {CAMERA_INDEX})…")
        cap = cv2.VideoCapture(CAMERA_INDEX)

        if not cap.isOpened():
            print(f"[CAM] ⚠  Caméra introuvable. Nouvel essai dans {RECONNECT_DELAY}s…")
            time.sleep(RECONNECT_DELAY)
            continue  # recommencer la boucle externe

        print(f"[CAM] ✓  Caméra ouverte sur l'index {CAMERA_INDEX}")
        consecutive_fails = 0
        old_alarm_state = False

        while True:   # boucle interne : lecture des frames
            t0 = time.time()
            ret, frame = cap.read()

            if not ret:
                consecutive_fails += 1
                print(f"[CAM] Image manquée ({consecutive_fails}/{MAX_FAIL_FRAMES})")
                time.sleep(0.05)

                if consecutive_fails >= MAX_FAIL_FRAMES:
                    print("[CAM] ⚠  Caméra déconnectée — libération et reconnexion…")
                    cap.release()
                    time.sleep(RECONNECT_DELAY)
                    break  # sortir de la boucle interne → relancer la boucle externe

                continue

            # Frame lue avec succès
            consecutive_fails = 0

            processed, offset, qr_data = process_vision_pipeline(frame)
            latency_ms = (time.time() - t0) * 1000

            # Envoyer les données à l'Arduino en temps réel
            send_to_arduino(offset, qr_data)

            # Mettre à jour la télémétrie partagée
            with telemetry_lock:
                old_qr = telemetry.get("qr_data")
                telemetry["offset"]     = int(offset)
                telemetry["qr_data"]    = qr_data
                telemetry["latency_ms"] = round(latency_ms, 2)
                
            # Logique d'affichage dans le terminal (Serial log)
            if qr_data and qr_data != old_qr:
                print(f"\n[VISION] 🟢 NOUVEAU QR CODE DÉTECTÉ : {qr_data}")
                if qr_data in ["LIGHT_ON", "LED_ON"]:
                    print("[ACTION] -> Ordre d'allumer la LED (Lumière) !")
                elif qr_data in ["LIGHT_OFF", "LED_OFF"]:
                    print("[ACTION] -> Ordre d'éteindre la LED !")
                elif qr_data == "STOP":
                    print("[ACTION] -> Arrêt d'urgence des moteurs !")
                else:
                    print(f"[ACTION] -> Commande logistique : {qr_data}")
                print(f"[SERIAL] -> Commande envoyée à l'Arduino : Q:{qr_data}\n")

            # --- Logique d'alarme dans le terminal ---
            h_f, w_f = frame.shape[:2]
            max_drift = int(w_f * 0.25)
            current_alarm_state = abs(offset) > max_drift
            
            if current_alarm_state and not old_alarm_state:
                print(f"\n[ALARM] ⚠️ ATTENTION : Le robot est hors trajectoire (Dérive: {int(offset)}px) !")
            elif not current_alarm_state and old_alarm_state:
                print(f"[INFO] ✅ Trajectoire récupérée au centre.\n")
                
            old_alarm_state = current_alarm_state

            # Encoder le frame en JPEG pour le streaming Flask
            _, jpg = cv2.imencode('.jpg', processed, [cv2.IMWRITE_JPEG_QUALITY, 75])
            with frame_lock:
                latest_frame_jpg = jpg.tobytes()

            # Maintenir environ 30 FPS
            elapsed = time.time() - t0
            time.sleep(max(0, (1.0 / 30) - elapsed))



# ==========================================
# 4. FLASK : SERVEUR MJPEG
# ==========================================
app = Flask(__name__)

def generate_frames():
    """Générateur MJPEG : envoie les frames JPEG en continu."""
    while True:
        with frame_lock:
            frame = latest_frame_jpg
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return "<h3>AGV Backend running. Stream: <a href='/video_feed'>/video_feed</a></h3>"

def flask_thread():
    print(f"[OK] Flask démarré → http://localhost:{FLASK_PORT}/video_feed")
    app.run(host='0.0.0.0', port=FLASK_PORT, debug=False, threaded=True)


# ==========================================
# 5. WEBSOCKET : SERVEUR TÉLÉMÉTRIE TEMPS RÉEL
# ==========================================
async def ws_handler(websocket):
    """Gère chaque client WebSocket : bidirectionnel (envoi télémétrie, réception commandes)."""
    ws_clients.add(websocket)
    print(f"[WS] Client connecté : {websocket.remote_address}")
    try:
        while True:
            # 1. Envoi de la télémétrie
            with telemetry_lock:
                payload = dict(telemetry)
            await websocket.send(json.dumps(payload))
            
            # 2. Réception non-bloquante des commandes du Dashboard
            try:
                message = await asyncio.wait_for(websocket.recv(), timeout=0.05)
                if isinstance(message, str) and message.startswith("M:"):
                    print(f"\n[MANUAL OVERRIDE] Commande reçue du Dashboard : {message}")
                    if arduino:
                        arduino.write((message + '\n').encode('utf-8'))
                        print(f"[SERIAL] -> Commande envoyée à l'Arduino : {message}\n")
                    else:
                        print(f"[SIMULATION] Commande de contrôle manuelle traitée : {message}\n")
            except asyncio.TimeoutError:
                pass # Normal, pas de message reçu ce cycle-ci
            except Exception as e:
                pass
                
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        ws_clients.discard(websocket)
        print(f"[WS] Client déconnecté")

async def ws_main():
    print(f"[OK] WebSocket démarré → ws://localhost:{WS_PORT}")
    async with websockets.serve(ws_handler, '0.0.0.0', WS_PORT):
        await asyncio.Future()  # Tourne indéfiniment

def websocket_thread():
    asyncio.run(ws_main())


# ==========================================
# 6. POINT D'ENTRÉE PRINCIPAL
# ==========================================
if __name__ == '__main__':
    print("=" * 50)
    print("  AGV Vision Backend — Démarrage")
    print("=" * 50)

    # Thread 1 : Capture + traitement vision
    t_cam = threading.Thread(target=camera_thread, daemon=True)
    t_cam.start()

    # Thread 2 : Serveur WebSocket
    t_ws = threading.Thread(target=websocket_thread, daemon=True)
    t_ws.start()

    # Thread principal : Serveur Flask (bloque ici)
    flask_thread()
