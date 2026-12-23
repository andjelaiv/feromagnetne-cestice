import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"


def predobrada(image):
    red = image[:, :, 2]

    filtered = cv2.medianBlur(red, 5)

    return red, filtered


def prikazi_rezultat(red, filtered):
    prije = cv2.resize(red, None, fx=0.25, fy=0.25)
    poslije = cv2.resize(filtered, None, fx=0.25, fy=0.25)

    comparison = cv2.hconcat([prije, poslije])

    cv2.imshow("Crveni kanal | Median filter", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


for path in sorted(IMAGES.glob("*.jpg")):
    image = cv2.imread(str(path))

    if image is None:
        print(f"Greska pri ucitavanju slike {path.name}")
        continue

    red, filtered = predobrada(image)

    print(f"Obradjena slika: {path.name}")

    if path.stem == "V1":
        prikazi_rezultat(red, filtered)