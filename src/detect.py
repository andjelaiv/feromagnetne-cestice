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


def morfoloska_obrada(mask):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    opened = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    return opened


def prikazi_rezultat(mask, opened, naziv):
    prije = cv2.resize(
        mask, None, fx=0.25, fy=0.25,
        interpolation=cv2.INTER_NEAREST
    )

    poslije = cv2.resize(
        opened, None, fx=0.25, fy=0.25,
        interpolation=cv2.INTER_NEAREST
    )

    comparison = cv2.hconcat([prije, poslije])

    cv2.imshow(f"{naziv} - Otsu | Opening", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


for path in sorted(IMAGES.glob("*.jpg")):
    image = cv2.imread(str(path))

    if image is None:
        print(f"Greska pri ucitavanju slike {path.name}")
        continue

    filtered = predobrada(image)

    threshold, mask = binarizacija(filtered)

    opened = morfoloska_obrada(mask)

    prije = cv2.connectedComponents(mask)[0] - 1
    poslije = cv2.connectedComponents(opened)[0] - 1

    print(f"{path.name} - Otsu prag: {threshold}")
    print(f"Broj regiona prije otvaranja: {prije}")
    print(f"Broj regiona poslije otvaranja: {poslije}")
    print()

    if path.stem in ["V1", "V3", "V5"]:
        prikazi_rezultat(mask, opened, path.stem)