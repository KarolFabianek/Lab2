# Zadanie 4.2 - task1_classifier: czas pojawienia sie i zmiany glownego obiektu.
# Analizowana jest klasa z najwyzszym score. Obiekt "pojawia sie" w pierwszej
# klatce, w ktorej score >= 0.60. Obiekt "znika", gdy pojawi sie inna klasa
# (score >= 0.60) albo gdy przez CZAS_ZNIKNIECIA s nie ma zadnej pewnej klasy.
import os
import time
import cv2
import mediapipe as mp

from picamera2 import Picamera2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "efficientnet_lite0.tflite"
PROG_POJAWIENIA = 0.60
CZAS_ZNIKNIECIA = 1.0     # [s] tolerancja na pojedyncze "zgubione" klatki
POKAZ_OKNO = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

options = vision.ImageClassifierOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    max_results=3,
    score_threshold=0.2
)
classifier = vision.ImageClassifier.create_from_options(options)

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

print("Kamera uruchomiona. Monitorowanie obiektow (score >= 0.60).")
print("Nacisnij 'q' w oknie lub Ctrl+C, aby zakonczyc program.")


def zegar(t):
    return time.strftime("%H:%M:%S", time.localtime(t))


# ---------------------------------------------------------
# Stan przechowywany pomiedzy kolejnymi klatkami
# ---------------------------------------------------------
current_object = None     # nazwa aktualnego obiektu
appearance_time = None    # kiedy sie pojawil
last_seen_time = None     # kiedy ostatnio byl widoczny z score >= 0.60


def zakoncz_obiekt(czas_znikniecia):
    global current_object, appearance_time, last_seen_time
    czas = czas_znikniecia - appearance_time
    print(f"[{zegar(czas_znikniecia)}] Obiekt zniknal: {current_object}")
    print(f"Czas obecnosci: {czas:.1f} s\n")
    current_object = None
    appearance_time = None
    last_seen_time = None


try:
    while True:
        rgb_frame = picam2.capture_array()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = classifier.classify(mp_image)
        teraz = time.time()

        # Klasa z najwyzszym score w tej klatce
        top = None
        if result.classifications and result.classifications[0].categories:
            top = result.classifications[0].categories[0]

        pewny = top is not None and top.score >= PROG_POJAWIENIA

        if pewny and top.category_name == current_object:
            # ten sam obiekt nadal przed kamera
            last_seen_time = teraz

        elif pewny:
            # nowa klasa: najpierw zamykamy poprzedni obiekt
            if current_object is not None:
                zakoncz_obiekt(teraz)
            current_object = top.category_name
            appearance_time = teraz
            last_seen_time = teraz
            print(f"[{zegar(teraz)}] Pojawil sie obiekt: {current_object}")

        elif current_object is not None and teraz - last_seen_time > CZAS_ZNIKNIECIA:
            # brak pewnej klasy przez dluzszy czas -> obiekt zniknal
            zakoncz_obiekt(last_seen_time)

        if POKAZ_OKNO:
            display_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            if current_object is not None:
                txt = f"{current_object}: {teraz - appearance_time:.1f} s"
            else:
                txt = "brak obiektu"
            cv2.putText(display_frame, txt, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("MediaPipe - Czas obecnosci obiektu", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

except KeyboardInterrupt:
    print("\nProgram przerwany przez Ctrl+C.")

finally:
    if current_object is not None:
        zakoncz_obiekt(time.time())
    picam2.stop()
    classifier.close()
    if POKAZ_OKNO:
        cv2.destroyAllWindows()
    print("Koniec programu.")
