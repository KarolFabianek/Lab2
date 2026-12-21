# Zadanie 6.2 - licznik osob w biezacej klatce.
# Liczba osob wypisywana jest w terminalu przy kazdej zmianie (oraz dla pierwszej
# klatki), a na obrazie wyswietlana stale.
from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import time

CONF = 0.5

model = YOLO("yolo11n.pt")

camera = Picamera2()
config = camera.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"})
camera.configure(config)
camera.start()
time.sleep(2)

print("Licznik osob uruchomiony. Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc.")

poprzednio = None

try:
    while True:
        frame = camera.capture_array()
        result = model(frame, conf=CONF, verbose=False)[0]

        persons = 0
        for box in result.boxes:
            name = model.names[int(box.cls[0])]
            if name == "person":
                persons += 1

        if persons != poprzednio:
            print(f"[{time.strftime('%H:%M:%S')}] Liczba osob: {persons}")
            poprzednio = persons

        annotated = result.plot()
        cv2.putText(annotated, f"Liczba osob: {persons}", (10, 470),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("YOLO - licznik osob", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    camera.stop()
    cv2.destroyAllWindows()
    print("Koniec programu.")
