# Zadanie 4.2 - odczytywanie wynikow YOLO: klasa i confidence kazdego wykrytego obiektu.
# Uzycie: python yolo_image2.py [plik.jpg]     (domyslnie motorcycle.jpg)
import sys
from ultralytics import YOLO

image = sys.argv[1] if len(sys.argv) > 1 else "motorcycle.jpg"

model = YOLO("yolo11n.pt")

results = model(image)

result = results[0]

print(f"Plik: {image}, liczba wykrytych obiektow: {len(result.boxes)}")

for box in result.boxes:

    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    class_name = model.names[class_id]

    print(
        f"Obiekt: {class_name}, "
        f"confidence: {confidence:.2f}"
    )
