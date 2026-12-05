# Zadanie 4.1 - task1_classifier rozbudowany o wypisywanie wynikow w terminalu.
# Do terminala trafiaja tylko klasy z score >= 0.40 (top 3 z kazdej klatki).
# Okno OpenCV pokazuje sie tylko, gdy jest dostepny ekran (np. VS Code na Pi
# albo SSH z DISPLAY=:0). Przez samo SSH program dziala w trybie terminalowym.
import os
import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "efficientnet_lite0.tflite"
PROG_TERMINAL = 0.40      # minimalny score do wypisania w terminalu
CO_ILE_S = 1.0            # wypisywanie raz na sekunde (czytelny terminal)
POKAZ_OKNO = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

# ---------------------------------------------------------
# 1. Konfiguracja modelu klasyfikatora
# ---------------------------------------------------------
options = vision.ImageClassifierOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    max_results=3,          # 3 najbardziej prawdopodobne klasy
    score_threshold=0.2     # minimalny prog pewnosci 20%
)
classifier = vision.ImageClassifier.create_from_options(options)

# ---------------------------------------------------------
# 2. Konfiguracja kamery Picamera2
# ---------------------------------------------------------
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

print("Kamera uruchomiona.")
print("Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc program.")

# ---------------------------------------------------------
# 3. Glowna petla programu
# ---------------------------------------------------------
prev_time = 0
ostatni_wydruk = 0

try:
    while True:
        rgb_frame = picam2.capture_array()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        classification_result = classifier.classify(mp_image)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time > 0 else 0
        prev_time = curr_time

        # Trzy najlepiej rozpoznane klasy z tej klatki
        categories = []
        if classification_result.classifications:
            categories = classification_result.classifications[0].categories[:3]

        # ---------------- wyniki w terminalu ----------------
        if curr_time - ostatni_wydruk >= CO_ILE_S:
            ostatni_wydruk = curr_time
            print(f"\n--- Wyniki klasyfikacji ---   (FPS: {fps:.1f})")
            wypisano = 0
            for idx, category in enumerate(categories):
                if category.score >= PROG_TERMINAL:
                    print(
                        f"{idx + 1}. {category.category_name} "
                        f"score: {category.score:.2f} "
                        f"({category.score * 100:.0f}%)"
                    )
                    wypisano += 1
            if wypisano == 0:
                print(f"(brak klas z score >= {PROG_TERMINAL:.2f})")

        # ---------------- wyniki na obrazie ----------------
        if POKAZ_OKNO:
            display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            for idx, category in enumerate(categories):
                label = f"{category.category_name}: {category.score:.2f}"
                cv2.putText(display_frame, label, (10, 70 + idx * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("MediaPipe - Image Classifier", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    picam2.stop()
    classifier.close()
    if POKAZ_OKNO:
        cv2.destroyAllWindows()
    print("Koniec programu.")
