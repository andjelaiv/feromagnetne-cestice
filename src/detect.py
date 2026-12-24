import cv2
import numpy as np
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IMAGES = ROOT / "images"
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"

MIN_AREA = 100
MAX_DUBINA = 12


def predobrada(image):
    red = image[:, :, 2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    red = cv2.GaussianBlur(red, (0, 0), 2)
    gray = cv2.GaussianBlur(gray, (0, 0), 2)

    filtered = cv2.addWeighted(
        red, 0.9, gray, 0.1, 0
    )

    return filtered

def binarizacija(filtered):
    _, mask = cv2.threshold(
        filtered,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return mask


def morfoloska_obrada(mask):
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    opened = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    return opened

def izdvoji_granice(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    detalji = cv2.GaussianBlur(
        gray, (0, 0), 2
    )

    okolina = cv2.GaussianBlur(
        detalji, (0, 0), 20
    )

    granice = cv2.subtract(okolina, detalji) > 40

    rezultat = mask.copy()
    rezultat[granice] = 0

    return rezultat

def razdvoji(region):
    okvir = cv2.copyMakeBorder(
        region, 1, 1, 1, 1,
        cv2.BORDER_CONSTANT, value=0
    )

    udaljenost = cv2.distanceTransform(
        okvir, cv2.DIST_L2, 5
    )[1:-1, 1:-1]

    dubina = min(MAX_DUBINA, udaljenost.max() / 4)

    jezgra = (udaljenost > dubina).astype(np.uint8)

    jezgra = cv2.morphologyEx(
        jezgra,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    # Uklanjanje malih jezgara
    _, ozn, stats, _ = cv2.connectedComponentsWithStats(
        jezgra
    )

    valid = stats[:, cv2.CC_STAT_AREA] >= MIN_AREA // 2
    valid[0] = False

    jezgra = valid[ozn].astype(np.uint8)

    if not jezgra.any():
        yield region
        return

    # Dodjeljivanje piksela najblizem jezgru
    _, oznake = cv2.distanceTransformWithLabels(
        1 - jezgra,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_CCOMP
    )

    oznake[region == 0] = 0

    for broj in range(1, int(oznake.max()) + 1):
        dio = (oznake == broj).astype(np.uint8)

        # Zadrzavanje najvece povezane komponente
        n, ozn, stats, _ = cv2.connectedComponentsWithStats(
            dio
        )

        if n > 2:
            najveci = 1 + np.argmax(
                stats[1:, cv2.CC_STAT_AREA]
            )

            dio = (ozn == najveci).astype(np.uint8)

        yield dio

def izdvoji_cestice(mask):
    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    cestice = []

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        if area < MIN_AREA:
            continue

        region = (labels[y:y+h, x:x+w] == i).astype(np.uint8)

        for dio in razdvoji(region):
            povrsina = cv2.countNonZero(dio)

            if povrsina < MIN_AREA:
                continue

            tacke = cv2.findNonZero(dio)

            (cx, cy), (width, height), angle = (
                cv2.minAreaRect(tacke)
            )

            if width < height:
                width, height = height, width
                angle += 90

            if height <= 0:
                continue

            cestice.append((
                round(cx + int(x), 2),
                round(cy + int(y), 2),
                povrsina,
                round(width, 2),
                round(height, 2),
                round(angle, 2) % 180
            ))

    return cestice


def sacuvaj_csv(cestice, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "centroid_x",
            "centroid_y",
            "area_px",
            "major_axis_px",
            "minor_axis_px",
            "orientation_deg"
        ])

        writer.writerows(cestice)


def iscrtaj_cestice(image, cestice):
    result = image.copy()

    for cx, cy, _, major, minor, angle in cestice:
        rect = ((cx, cy), (major, minor), angle)

        box = cv2.boxPoints(rect)
        box = np.round(box).astype(np.int32)

        cv2.drawContours(
            result, [box], 0, (0, 255, 0), 2
        )

    return result


def main():
    PREDICTIONS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    slike = sorted(IMAGES.glob("*.jpg"))

    if not slike:
        raise FileNotFoundError("Nema JPG slika u folderu images.")

    for path in slike:
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(
                f"Greska pri ucitavanju slike {path.name}"
            )

        filtered = predobrada(image)

        mask = binarizacija(filtered)

        opened = morfoloska_obrada(mask)

        final_mask = izdvoji_granice(image, opened)

        cestice = izdvoji_cestice(final_mask)

        csv_path = PREDICTIONS / f"{path.stem}.csv"
        sacuvaj_csv(cestice, csv_path)

        result = iscrtaj_cestice(image, cestice)

        result_path = RESULTS / f"{path.stem}.png"

        if not cv2.imwrite(str(result_path), result):
            raise OSError(
                f"Greska pri cuvanju slike {path.name}"
            )

        print(f"{path.name} - Broj cestica: {len(cestice)}")

if __name__ == "__main__":
    main()