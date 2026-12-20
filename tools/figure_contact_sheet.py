"""Build desktop and mobile inspection sheets outside the published asset tree."""
from pathlib import Path

from PIL import Image


def save_contact_sheet(source, stems, mobile, *, width, columns, gutter, background,
                       name="contact-sheet"):
    suffix = "-mobile" if mobile else ""
    thumbnails = []
    for stem in stems:
        with Image.open(source / f"{stem}{suffix}.png") as image:
            height = round(image.height * width / image.width)
            thumbnails.append(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS))

    rows = [thumbnails[i:i + columns] for i in range(0, len(thumbnails), columns)]
    heights = [max(image.height for image in row) for row in rows]
    size = (columns * width + (columns - 1) * gutter, sum(heights) + (len(rows) - 1) * gutter)
    sheet = Image.new("RGB", size, background)
    top = 0
    for row, height in zip(rows, heights):
        for column, image in enumerate(row):
            sheet.paste(image, (column * (width + gutter), top))
        top += height + gutter

    directory = Path(__file__).resolve().parents[1] / "_draft" / "_checks" / "figures" / source.name
    directory.mkdir(parents=True, exist_ok=True)
    stem = name + ("-mobile" if mobile else "-desktop")
    sheet.save(directory / f"{stem}.png")
    return stem, sheet.width, sheet.height
