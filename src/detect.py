import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"


def prikazi_kanale(image):
    blue, green, red = cv2.split(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Original", cv2.resize(image, None, fx=0.25, fy=0.25))
    cv2.imshow("Crveni kanal", cv2.resize(red, None, fx=0.25, fy=0.25))
    cv2.imshow("Zeleni kanal", cv2.resize(green, None, fx=0.25, fy=0.25))
    cv2.imshow("Plavi kanal", cv2.resize(blue, None, fx=0.25, fy=0.25))
    cv2.imshow("Grayscale", cv2.resize(gray, None, fx=0.25, fy=0.25))

    cv2.waitKey(0)
    cv2.destroyAllWindows()


for path in sorted(IMAGES.glob("*.jpg")):
    image = cv2.imread(str(path))

    if image is None:
        print(f"Greska pri ucitavanju slike {path.name}")
        continue

    height, width = image.shape[:2]

    print(f"{path.name}: {width} x {height}")

    if path.stem == "V1":
        prikazi_kanale(image)