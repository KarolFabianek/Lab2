# Zadanie 4.3 - task2_detector: zliczanie wykrytych obiektow w kazdej klatce.
import os
import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "efficientdet_lite0.tflite"
CO_ILE_S = 1.0            # wypisywanie raz na sekunde (czytelny terminal)
POKAZ_OKNO = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

options = vision.ObjectDetectorOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    score_threshold=0.45,   # minimalna pewnosc detekcji
    max_results=5           # maksymalna liczba obiektow
)
detector = vision.ObjectDetector.create_from_options(options)

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

print("Kamera uruchomiona. Zliczanie obiektow uruchomione.")
print("Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc program.")

prev_time = 0
ostatni_wydruk = 0

try:
    while True:
        rgb_frame = picam2.capture_array()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
        prev_time = curr_time

        # ---------------- zliczanie obiektow ----------------
        object_count = {}
        for detection in detection_result.detections:
            name = detection.categories[0].category_name
            object_count[name] = object_count.get(name, 0) + 1

        if curr_time - ostatni_wydruk >= CO_ILE_S:
            ostatni_wydruk = curr_time
            print(f"\n--- Wykryte obiekty ---   (FPS: {fps:.1f})")
            for name, count in sorted(object_count.items()):
                print(f"{name}: {count}")
            print(f"  Razem: {sum(object_count.values())}")

        # ---------------- obraz z ramkami ----------------
        if POKAZ_OKNO:
            display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            for detection in detection_result.detections:
                bbox = detection.bounding_box
                cv2.rectangle(display_frame,
                              (bbox.origin_x, bbox.origin_y),
                              (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                              (0, 165, 255), 2)
                category = detection.categories[0]
                cv2.putText(display_frame,
                            f"{category.category_name} ({category.score:.2f})",
                            (bbox.origin_x, max(bbox.origin_y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            cv2.putText(display_frame,
                        f"FPS: {fps:.1f} | Obiekty: {len(detection_result.detections)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("MediaPipe - Object Detector", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    picam2.stop()
    detector.close()
    if POKAZ_OKNO:
        cv2.destroyAllWindows()
    print("Koniec programu.")
