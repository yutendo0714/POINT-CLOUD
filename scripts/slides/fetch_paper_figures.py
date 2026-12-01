"""Fetch the official RENO paper and render attributed, high-resolution crops.

Run from the repository root after ``source env/activate.sh``. The PDF remains
in ``tmp/slide_review/papers``; output slide images and provenance are written
to ``outputs/slides/2026-12-02/assets/revised``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "tmp/slide_review/papers"
OUT = ROOT / "outputs/slides/2026-12-02/assets/revised"
URL = (
    "https://openaccess.thecvf.com/content/CVPR2025/papers/"
    "You_RENO_Real-Time_Neural_Compression_for_3D_LiDAR_Point_Clouds_CVPR_2025_paper.pdf"
)
TITLE = "RENO: Real-Time Neural Compression for 3D LiDAR Point Clouds"
# PDF coordinates in points, origin at the top-left. Captions are excluded.
CROPS = {
    "reno_fig2.png": (2, (55, 66, 557, 250)),
    "reno_fig2ab.png": (2, (55, 66, 557, 152)),
    "reno_fig2c.png": (2, (127, 156, 491, 250)),
    "reno_fig3.png": (3, (55, 65, 557, 258)),
}


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pdf_path = CACHE / "reno_cvpr2025.pdf"
    if not pdf_path.exists():
        request = Request(URL, headers={"User-Agent": "Mozilla/5.0 (paper figure fetch)"})
        with urlopen(request, timeout=30) as response:
            body = response.read()
        if not body.startswith(b"%PDF"):
            raise ValueError("The publisher did not return a PDF.")
        pdf_path.write_bytes(body)
    pdf = pymupdf.open(pdf_path)
    figures = {}
    for name, (page_number, bounds) in CROPS.items():
        page = pdf[page_number - 1]
        clip = pymupdf.Rect(bounds)
        pixmap = page.get_pixmap(dpi=300, clip=clip, alpha=False)
        pixmap.save(OUT / name)
        figures[name] = {
            "page_one_based": page_number,
            "crop_pdf_points": bounds,
            "dpi": 300,
            "pixels": [pixmap.width, pixmap.height],
            "caption_included": False,
        }
    provenance = {
        "paper_title": TITLE,
        "venue": "CVPR 2025",
        "publisher_pdf_url": URL,
        "source_cache": str(pdf_path.relative_to(ROOT)),
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "figure_2_caption_opening": "Figure 2. Comparison of learned LPCC pipelines.",
        "figure_2_description": (
            "A conceptual comparison of three pipelines: multistage sparse-tensor upsampling, "
            "multilevel octree generation, and RENO's sparse occupancy representation with "
            "one-shot occupancy inference. Depth d to d+1 is the illustrative example. "
            "The speed assessments in the diagram belong to the RENO authors and are not "
            "new measurements by this research project."
        ),
        "figure_3_description": "The RENO architecture, showing fast occupancy generation, coordinate generation, and target occupancy prediction.",
        "transformation": "Render a rectangular crop from the unmodified official publisher PDF; no redrawing or content editing.",
        "figures": figures,
    }
    (OUT / "reno_figure_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"source": URL, "outputs": figures}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
