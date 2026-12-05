"""Synthetic edge cases, explicitly excluded from real-report savings totals."""
from pathlib import Path
import fitz
from .store import write, sha


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    native = fitz.open()
    page = native.new_page(width=500, height=600)
    page.insert_text((30, 35), "SYNTHETIC TEST / NOT AN INVESTMENT REPORT", fontsize=12)
    page.insert_text((30, 65), "Figure 1: Revenue and margin", fontsize=12)
    page.insert_text((30, 85), "USD million; periods FY2024 / FY2025", fontsize=9)
    page.draw_line((60, 350), (450, 350)); page.draw_line((60, 130), (60, 350))
    page.draw_rect(fitz.Rect(120, 220, 190, 350), color=(0, .2, .7), fill=(0, .2, .7))
    page.draw_rect(fitz.Rect(280, 160, 350, 350), color=(0, .5, .3), fill=(0, .5, .3))
    page.insert_text((125, 210), "100.0", fontsize=8)
    page.insert_text((285, 150), "150.0", fontsize=8)
    page.insert_text((115, 370), "FY2024", fontsize=9)
    page.insert_text((275, 370), "FY2025", fontsize=9)
    page.insert_text((30, 405), "Source: synthetic fixture. Excludes discontinued operations.", fontsize=8)
    page.insert_text((30, 425), "Margin: -12.5%; footnote continues on the following page.", fontsize=8)
    image = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    image.save(folder/"scan.png")
    second = native.new_page(width=500, height=600)
    second.insert_text((30, 40), "Figure 1 continued: amounts are unaudited; margin is adjusted.", fontsize=9)
    native.save(folder/"cross-page.pdf"); native.close()
    scan = fitz.open(); page = scan.new_page(width=500, height=600)
    page.insert_image(page.rect, filename=str(folder/"scan.png"))
    scan.save(folder/"scanned.pdf"); scan.close()
    write(folder/"ground-truth.json", {"synthetic": True, "facts": ["USD million", "FY2024", "100.0", "FY2025", "150.0", "-12.5%", "unaudited", "adjusted"],
          "figure_regions": [{"page": 1, "bbox": [25, 50, 480, 440]}, {"page": 2, "bbox": [25, 25, 480, 55]}],
          "sources": {p.name: sha(p.read_bytes()) for p in folder.glob("*.pdf")}})
    return str(folder)
