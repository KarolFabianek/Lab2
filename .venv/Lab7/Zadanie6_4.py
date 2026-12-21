# Zadanie 6.4 - detekcja wybranego obiektu.
# Komunikat "OBJECT DETECTED" pojawia sie tylko wtedy, gdy w kadrze jest wybrany
# przedmiot (klasa ze zbioru COCO).
# Wybrany obiekt: kubek - klasa "cup" (jeden z przedmiotow podanych w instrukcji).
# Inny obiekt mozna podac jako argument, np.:  python Zadanie6_4.py bottle
from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import sys
import time

CEL = sys.argv[1] if len(sys.argv) > 1 else "cup"
CONF = 0.5          # prog jak w programie yolo_live.py
CO_ILE_S = 1.0

model = YOLO("yolo11n.pt")
if CEL not in model.names.values():
    raise SystemExit(f"Klasa '{CEL}' nie wystepuje w zbiorze COCO.")

camera = Picamera2()
config = camera.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"})
camera.configure(config)
camera.start()
time.sleep(2)

print(f"Szukany obiekt: {CEL} (conf >= {CONF}). "
      "Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc.")

ostatni_wydruk = 0
widoczny = False

try:
    while True:
        frame = camera.capture_array()
        result = model(frame, conf=CONF, verbose=False)[0]

        pewnosci = [float(b.conf[0]) for b in result.boxes
                    if model.names[int(b.cls[0])] == CEL]
        annotated = result.plot()
        teraz = time.time()

        if pewnosci:
            cv2.putText(annotated, "OBJECT DETECTED", (10, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            if not widoczny or teraz - ostatni_wydruk >= CO_ILE_S:
                ostatni_wydruk = teraz
                czas = time.strftime("%H:%M:%S")
                print(f"[{czas}] OBJECT DETECTED: {CEL} "
                      f"(confidence: {max(pewnosci):.2f})")
            widoczny = True
        else:
            widoczny = False

        cv2.imshow(f"YOLO - szukany obiekt: {CEL}", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    camera.stop()
    cv2.destroyAllWindows()
    print("Koniec programu.")
