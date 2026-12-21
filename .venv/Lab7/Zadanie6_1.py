# Zadanie 6.1 - wykrywanie czlowieka.
# Komunikat "WYKRYTO CZLOWIEKA!" pojawia sie tylko wtedy, gdy YOLO wykryje klase person.
# Aby nie zalewac terminala, komunikat wypisywany jest co najwyzej raz na sekunde.
from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import time

CONF = 0.5          # prog confidence detekcji
CO_ILE_S = 1.0      # minimalny odstep miedzy komunikatami [s]

model = YOLO("yolo11n.pt")

camera = Picamera2()
config = camera.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"})
camera.configure(config)
camera.start()
time.sleep(2)

print("Wykrywanie czlowieka uruchomione. "
      "Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc.")

ostatni_komunikat = 0

try:
    while True:
        frame = camera.capture_array()
        result = model(frame, conf=CONF, verbose=False)[0]

        # najwyzszy confidence klasy person w biezacej klatce (None = brak osoby)
        najlepszy = None
        for box in result.boxes:
            name = model.names[int(box.cls[0])]
            if name == "person":
                c = float(box.conf[0])
                najlepszy = c if najlepszy is None else max(najlepszy, c)

        annotated = result.plot()
        teraz = time.time()
        if najlepszy is not None:
            cv2.putText(annotated, "WYKRYTO CZLOWIEKA!", (10, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            if teraz - ostatni_komunikat >= CO_ILE_S:
                ostatni_komunikat = teraz
                czas = time.strftime("%H:%M:%S")
                print(f"[{czas}] WYKRYTO CZLOWIEKA! "
                      f"(person, confidence: {najlepszy:.2f})")

        cv2.imshow("YOLO - wykrywanie czlowieka", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    camera.stop()
    cv2.destroyAllWindows()
    print("Koniec programu.")
