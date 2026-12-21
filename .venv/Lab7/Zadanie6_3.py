# Zadanie 6.3 - warunkowy confidence.
# Klasa person jest uwzgledniana tylko wtedy, gdy jej confidence >= PROG.
# Prog podaje sie jako argument, np.:
#     python Zadanie6_3.py 0.3     oraz     python Zadanie6_3.py 0.7
# Model uruchamiany jest z niskim progiem (0.25), aby w terminalu bylo widac takze
# detekcje odrzucone przez warunek - pozwala to porownac oba progi na tych samych
# klatkach.
from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import sys
import time

PROG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
CO_ILE_S = 1.0

model = YOLO("yolo11n.pt")

camera = Picamera2()
config = camera.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"})
camera.configure(config)
camera.start()
time.sleep(2)

print(f"Warunkowy confidence: person uwzgledniany gdy conf >= {PROG:.2f}. "
      "Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc.")

ostatni_wydruk = 0

try:
    while True:
        frame = camera.capture_array()
        result = model(frame, conf=0.25, verbose=False)[0]

        przyjete, odrzucone = [], []
        annotated = frame.copy()
        for box in result.boxes:
            if model.names[int(box.cls[0])] != "person":
                continue
            c = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if c >= PROG:
                przyjete.append(c)
                kolor = (0, 200, 0)          # zielona ramka - osoba uwzgledniona
            else:
                odrzucone.append(c)
                kolor = (0, 0, 255)          # czerwona ramka - ponizej progu
            cv2.rectangle(annotated, (x1, y1), (x2, y2), kolor, 2)
            cv2.putText(annotated, f"person {c:.2f}", (x1 + 3, max(y1 + 20, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, kolor, 2)

        teraz = time.time()
        if teraz - ostatni_wydruk >= CO_ILE_S:
            ostatni_wydruk = teraz
            p = ", ".join(f"{c:.2f}" for c in przyjete) or "-"
            o = ", ".join(f"{c:.2f}" for c in odrzucone) or "-"
            czas = time.strftime("%H:%M:%S")
            print(f"[{czas}] conf >= {PROG:.2f}: liczba osob {len(przyjete)} "
                  f"| uwzglednione: {p} | odrzucone: {o}")

        cv2.putText(annotated, f"conf >= {PROG:.2f}  osoby: {len(przyjete)}", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        cv2.imshow(f"YOLO - person conf >= {PROG:.2f}", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    camera.stop()
    cv2.destroyAllWindows()
    print("Koniec programu.")
