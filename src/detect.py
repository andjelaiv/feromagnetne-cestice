import cv2
import numpy as np
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IMAGES = ROOT / "images"
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"


def predobrada(image):
    red = image[:, :, 2]
    filtered = cv2.medianBlur(red, 5)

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


def izdvoji_cestice(mask):
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    cestice = []

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        if area < 100:
            continue

        cx, cy = centroids[i]

        region = labels[y:y+h, x:x+w]

        component = (region == i).astype(np.uint8)

        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
            offset=(int(x), int(y))
        )

        if not contours:
            continue

        points = np.vstack(contours)

        rect = cv2.minAreaRect(points)

        _, (width, height), angle = rect

        if width < height:
            width, height = height, width
            angle += 90

        angle = angle % 180

        if height <= 0:
            continue

        cestice.append((
            round(float(cx), 2),
            round(float(cy), 2),
            int(area),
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

    for cx, cy, area, major, minor, angle in cestice:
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

    for path in sorted(IMAGES.glob("*.jpg")):
        image = cv2.imread(str(path))

        if image is None:
            print(f"Greska pri ucitavanju slike {path.name}")
            continue

        filtered = predobrada(image)
        mask = binarizacija(filtered)
        opened = morfoloska_obrada(mask)

        cestice = izdvoji_cestice(opened)

        csv_path = PREDICTIONS / f"{path.stem}.csv"
        sacuvaj_csv(cestice, csv_path)

        result = iscrtaj_cestice(image, cestice)

        result_path = RESULTS / f"{path.stem}.png"
        cv2.imwrite(str(result_path), result)

        print(f"{path.name} - Broj cestica: {len(cestice)}")


if __name__ == "__main__":
    main()