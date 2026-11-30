# Zadanie 3.3 - rozpoznawanie prostych gestow na podstawie 21 punktow dloni
# Uzycie: python Zadanie3_3.py [plik.jpg|plik.png]   (domyslnie photo.jpg)
import sys
import math
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

plik = sys.argv[1] if len(sys.argv) > 1 else "photo.jpg"

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3
)


def odl(a, b):
    # odleglosc miedzy dwoma punktami w plaszczyznie obrazu (x, y)
    return math.hypot(a.x - b.x, a.y - b.y)


def palec_wyprostowany(hand, tip, pip):
    # Palec wyprostowany = czubek (tip) dalej od nadgarstka (0) niz staw PIP.
    # Dziala niezaleznie od obrotu dloni (np. dlon pozioma przy kciuku w gore).
    return odl(hand[tip], hand[0]) > odl(hand[pip], hand[0])


with HandLandmarker.create_from_options(options) as landmarker:

    print("Wczytywanie zdjecia:", plik)
    image = mp.Image.create_from_file(plik)
    print("Rozmiar:", image.width, "x", image.height)

    result = landmarker.detect(image)

    if not result.hand_landmarks:
        print("Nie wykryto dloni.")
        sys.exit(0)

    hand = result.hand_landmarks[0]
    print("Wykryto dlon!\n")

    # Wariant z podpowiedzi (os Y rosnie w dol obrazu, wiec "wyzej" = mniejsze y)
    index_up_y = hand[8].y < hand[6].y
    middle_up_y = hand[12].y < hand[10].y

    # Wariant odporny na obrot dloni
    index_up = palec_wyprostowany(hand, 8, 6)
    middle_up = palec_wyprostowany(hand, 12, 10)
    ring_up = palec_wyprostowany(hand, 16, 14)
    pinky_up = palec_wyprostowany(hand, 20, 18)
    # Kciuk: czubek (4) dalej od podstawy malego palca (17) niz staw IP (3)
    thumb_out = odl(hand[4], hand[17]) > odl(hand[3], hand[17])

    print(f"[podpowiedz y] wskazujacy: {index_up_y}, srodkowy: {middle_up_y}")
    print(f"kciuk: {thumb_out}, wskazujacy: {index_up}, srodkowy: {middle_up}, "
          f"serdeczny: {ring_up}, maly: {pinky_up}\n")

    # 1. Palec wskazujacy wyprostowany?
    if index_up:
        print("1. Palec wskazujacy jest wyprostowany")
    else:
        print("1. Palec wskazujacy jest zgiety")

    # 2. Palec srodkowy wyprostowany?
    if middle_up:
        print("2. Palec srodkowy jest wyprostowany")
    else:
        print("2. Palec srodkowy jest zgiety")

    # 3. Gest victory: wskazujacy i srodkowy wyprostowane, reszta zwinieta
    if index_up and middle_up and not ring_up and not pinky_up:
        print("3. Rozpoznano gest VICTORY (V)")
    else:
        print("3. To nie jest gest victory")

    # 4. OK / NIE OK: kciuk wyprostowany, pozostale palce zwiniete
    reszta_zwinieta = not (index_up or middle_up or ring_up or pinky_up)
    if thumb_out and reszta_zwinieta:
        if hand[4].y < hand[2].y:      # czubek kciuka powyzej jego podstawy
            print("4. Kciuk w gore - OK")
        else:
            print("4. Kciuk w dol - NIE OK")
    else:
        print("4. Nie rozpoznano gestu kciuka")

    # Dodatkowo: gest z podpowiedzi
    if index_up and not middle_up and not ring_up and not pinky_up:
        print("Palec wskazujacy wyprostowany (pozostale zwiniete)")
