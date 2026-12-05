# Zadanie 4.4 - task2_detector: monitorowanie pojawiania i znikania obiektow.
# Rejestruje pojawienie sie klasy, czas pojawienia, znikniecie, czas znikniecia
# i calkowity czas obecnosci. Klasa uznawana jest za znikniety obiekt dopiero,
# gdy nie ma jej przez CZAS_ZNIKNIECIA s (detektor czasem gubi pojedyncze klatki).
import os
import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "efficientdet_lite0.tflite"
CZAS_ZNIKNIECIA = 1.0     # [s]
POKAZ_OKNO = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

options = vision.ObjectDetectorOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    score_threshold=0.45,
    max_results=5
)
detector = vision.ObjectDetector.create_from_options(options)

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

print("Kamera uruchomiona. Monitorowanie obiektow uruchomione.")
print("Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc program.\n")


def zegar(t):
    return time.strftime("%H:%M:%S", time.localtime(t))


active_objects = {}   # klasa -> czas pojawienia sie
last_seen = {}        # klasa -> czas ostatniej detekcji


def znikniecie(name, czas_znikniecia):
    duration = czas_znikniecia - active_objects[name]
    print(f"[{zegar(czas_znikniecia)}] ZNIKNAL: {name}")
    print(f"Czas obecnosci: {duration:.1f} s\n")
    del active_objects[name]
    del last_seen[name]


try:
    while True:
        rgb_frame = picam2.capture_array()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)
        teraz = time.time()

        widoczne = {d.categories[0].category_name for d in detection_result.detections}

        # pojawienie sie nowych klas
        for name in sorted(widoczne):
            if name not in active_objects:
                active_objects[name] = teraz
                print(f"[{zegar(teraz)}] POJAWIL SIE: {name}")
            last_seen[name] = teraz

        # znikniecie klas niewidocznych dluzej niz CZAS_ZNIKNIECIA
        for name in list(active_objects):
            if teraz - last_seen[name] > CZAS_ZNIKNIECIA:
                znikniecie(name, last_seen[name])

        if POKAZ_OKNO:
            display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            for detection in detection_result.detections:
                bbox = detection.bounding_box
                cv2.rectangle(display_frame,
                              (bbox.origin_x, bbox.origin_y),
                              (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                              (0, 165, 255), 2)
                name = detection.categories[0].category_name
                cv2.putText(display_frame,
                            f"{name} {teraz - active_objects[name]:.1f} s",
                            (bbox.origin_x, max(bbox.origin_y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.imshow("MediaPipe - Monitorowanie obiektow", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    koniec = time.time()
    for name in list(active_objects):
        znikniecie(name, koniec)
    picam2.stop()
    detector.close()
    if POKAZ_OKNO:
        cv2.destroyAllWindows()
    print("Koniec programu.")
