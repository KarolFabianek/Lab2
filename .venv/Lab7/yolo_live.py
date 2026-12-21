# Zadanie 5.1 - detekcja YOLO11n w czasie rzeczywistym z kamery Raspberry Pi.
# Zakonczenie: klawisz q w oknie obrazu lub Ctrl+C w terminalu.
from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import time

model = YOLO("yolo11n.pt")

camera = Picamera2()

config = camera.create_preview_configuration(
    main={
        "size": (640, 480),
        "format": "RGB888"      # w pamieci kolejnosc B, G, R - taka jak w OpenCV
    }
)

camera.configure(config)
camera.start()

time.sleep(2)

print("Detekcja YOLO uruchomiona. Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc.")

try:
    while True:

        frame = camera.capture_array()

        results = model(
            frame,
            conf=0.5,
            verbose=False
        )

        annotated_frame = results[0].plot()

        cv2.imshow(
            "YOLO - Raspberry Pi",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    camera.stop()
    cv2.destroyAllWindows()
    print("Koniec programu.")
