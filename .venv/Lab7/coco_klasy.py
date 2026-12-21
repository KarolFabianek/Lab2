# Zadanie 3: sprawdzenie etykiet zbioru COCO rozpoznawanych przez model YOLO11n.
# Uzycie: python coco_klasy.py
# Program wypisuje numer i nazwe kazdej z 80 klas zapisanych w modelu (model.names).
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

print(f"Model yolo11n.pt rozpoznaje {len(model.names)} klas zbioru COCO:")
for numer, nazwa in model.names.items():
    print(f"{numer:2d}: {nazwa}")
