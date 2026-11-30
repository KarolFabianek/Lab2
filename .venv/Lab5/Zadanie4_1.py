# Zadanie 4.1 - GestyMediapipe.py rozszerzony o liczenie wyprostowanych palcow
# na biezaco (obraz z kamery Raspberry Pi, tryb LIVE_STREAM).
import time
import math
import mediapipe as mp
from picamera2 import Picamera2

# ---------------------------------------------------------
# 1. Konfiguracja kamery
# ---------------------------------------------------------
picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (640, 480), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
time.sleep(1)

# ---------------------------------------------------------
# 2. Konfiguracja MediaPipe
# ---------------------------------------------------------
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

ostatni_wynik = None   # zeby nie zasypywac konsoli identycznymi liniami


def odl(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def policz_palce(hand):
    # palec wyprostowany = czubek dalej od nadgarstka (0) niz staw PIP
    palce = 0
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if odl(hand[tip], hand[0]) > odl(hand[pip], hand[0]):
            palce += 1
    # kciuk: czubek (4) dalej od podstawy malego palca (17) niz staw IP (3)
    if odl(hand[4], hand[17]) > odl(hand[3], hand[17]):
        palce += 1
    return palce


def print_result(result, output_image, timestamp_ms):
    global ostatni_wynik

    if not result.hand_landmarks:
        wynik = "Brak dloni w kadrze"
    else:
        czesci = []
        suma = 0
        for i, hand in enumerate(result.hand_landmarks):
            n = policz_palce(hand)
            suma += n
            gest = result.gestures[i][0] if result.gestures else None
            nazwa = gest.category_name if gest else "-"
            czesci.append(f"dlon {i + 1}: {n} palcow ({nazwa})")
        wynik = f"Palce: {suma} | " + ", ".join(czesci)

    if wynik != ostatni_wynik:
        print(wynik)
        ostatni_wynik = wynik


options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=print_result,
)

# ---------------------------------------------------------
# 3. Uruchomienie Gesture Recognizer
# ---------------------------------------------------------
with GestureRecognizer.create_from_options(options) as recognizer:
    print("Liczenie palcow uruchomione. Ctrl+C aby zakonczyc.")
    try:
        while True:
            rgb_frame = picam2.capture_array()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.monotonic() * 1000)
            recognizer.recognize_async(mp_image, timestamp_ms)
    except KeyboardInterrupt:
        print("\nKoniec programu.")

# ---------------------------------------------------------
# 4. Zatrzymanie kamery
# ---------------------------------------------------------
picam2.stop()
