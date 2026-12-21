# Zadanie 4.1 - pierwsza detekcja YOLO na pojedynczym obrazie.
# Uzycie: python yolo_image.py [plik.jpg]      (domyslnie motorcycle.jpg)
# Wynik zapisywany jest jako result_<nazwa>.jpg, np. result_bicycle1.jpg.
import os
import sys
from ultralytics import YOLO

image = sys.argv[1] if len(sys.argv) > 1 else "motorcycle.jpg"

model = YOLO("yolo11n.pt")          # przy pierwszym uruchomieniu model jest pobierany

results = model(image)

results[0].show()                    # podglad obrazu z zaznaczonymi obiektami

wynik = "result_" + os.path.basename(image)
results[0].save(filename=wynik)
print("Zapisano:", wynik)
