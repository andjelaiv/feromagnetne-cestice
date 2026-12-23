import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"


def predobrada(image):
    red = image[:, :, 2]
    filtered = cv2.medianBlur(red, 5)

    return filtered


def binarizacija(filtered):
    threshold, mask = cv2.threshold(
        filtered,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return threshold, mask


def prikazi_rezultat(filtered, mask):
    prije = cv2.resize(filtered, None, fx=0.25, fy=0.25)

    poslije = cv2.resize(
        mask,
        None,
        fx=0.25,
        fy=0.25,
        interpolation=cv2.INTER_NEAREST
    )

    comparison = cv2.hconcat([prije, poslije])

    cv2.imshow("Median filter | Otsu binarizacija", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


for path in sorted(IMAGES.glob("*.jpg")):
    image = cv2.imread(str(path))

    if image is None:
        print(f"Greska pri ucitavanju slike {path.name}")
        continue

    filtered = predobrada(image)

    threshold, mask = binarizacija(filtered)

    print(f"{path.name} - Otsu prag: {threshold}")

    if path.stem in ["V1", "V3", "V5"]:
        prikazi_rezultat(filtered, mask)