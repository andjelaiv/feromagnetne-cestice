import cv2
import numpy as np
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


def izdvoji_cestice(mask):
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    areas = stats[:, cv2.CC_STAT_AREA]

    valid = areas >= 100
    valid[0] = False

    clean_mask = np.zeros_like(mask)
    clean_mask[valid[labels]] = 255

    broj_cestica = np.count_nonzero(valid)

    return clean_mask, broj_cestica


def prikazi_rezultat(opened, clean_mask, naziv):
    prije = cv2.resize(
        opened, None, fx=0.25, fy=0.25,
        interpolation=cv2.INTER_NEAREST
    )

    poslije = cv2.resize(
        clean_mask, None, fx=0.25, fy=0.25,
        interpolation=cv2.INTER_NEAREST
    )

    comparison = cv2.hconcat([prije, poslije])

    cv2.imshow(f"{naziv} - Opening | Filtriranje", comparison)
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

    clean_mask, broj_cestica = izdvoji_cestice(opened)

    print(f"{path.name} - Broj kandidata: {broj_cestica}")

    if path.stem in ["V1", "V3", "V5"]:
        prikazi_rezultat(opened, clean_mask, path.stem)