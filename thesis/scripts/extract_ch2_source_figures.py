"""Вырезка заимствованных рисунков главы 2 из PDF-источников библиотеки sources/.

Образец — scripts/extract_ch1_source_figures.py. Рисунки сохраняются растром
(PNG, 400 dpi), чтобы в итоговый PDF ВКР не попадал извлекаемый текст исходных
страниц. Заявки на рисунки — work/chapter2/fig_requests/ch2.json; рамки в пунктах,
начало координат — левый верхний угол страницы, страница PDF — с 1.

Отличие от главы 1 — необязательное поле mask: список прямоугольников (в тех же
координатах страницы), которые перед растеризацией закрываются белой заливкой.
Страница изменяется только в памяти, исходный PDF не перезаписывается. Маска
применяется к рисункам документа с расчётами по программе ТЕМПА-СК (S14): в поле
его графиков впечатана надпись с фамилией автора документа, а по решению
пользователя от 28.09.2026 (AGENTS.md) автор документа S14 в ВКР не упоминается.
Закрывается только эта строка надписи; данные, оси и легенды не изменяются.

Для каждого рисунка в манифест записываются исходный файл и его SHA-256, страница,
рамка, маски и их причина, разрешение и SHA-256 результата.

Запуск (окружение проекта):
    /Users/suchotin/pinn/.venv/bin/python scripts/extract_ch2_source_figures.py
Результат: figures/chapter2/src_*.png и figures/chapter2/source_figures_manifest.json.
"""
import hashlib
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sources"
OUT = ROOT / "figures" / "chapter2"
REQUESTS = ROOT / "work" / "chapter2" / "fig_requests"
DPI = 400

MASK_REASON_S14 = (
    "первая строка надписи в поле графика (фамилия автора документа и название "
    "программы) закрыта белым прямоугольником: по решению пользователя от 28.09.2026 "
    "(AGENTS.md) автор документа S14 в ВКР не упоминается; вторая строка надписи "
    "(Vertical Channel), рамка надписи, данные и оси не изменены"
)

# id: (файл источника, страница PDF, (x0, y0, x1, y1) в pt, маски, что показано)
FIGURES = {
    "s14_fragmentation": (
        "S14_Churkin_TEMPA_SC_Benchmark.pdf", 2, (100.0, 248.0, 512.0, 600.0), [],
        "Рис. 2 описания расчётов по программе ТЕМПА-СК (PDF с. 2), схема без легенды: "
        "разбиение ТВС по высоте — основные каналы i, j с основными контрольными объёмами "
        "(жёлтые; масса, энергия), канал связи ij с поперечными объёмами связи (голубые), "
        "основные каналы с продольными объёмами связи (зелёные; продольный импульс), слои "
        "с граничными условиями (белые); внизу — сечения объёмов; растр. Легенда (второе "
        "изображение страницы, y > 603 pt) не вырезается, цвета пояснены в подписи. В "
        "тексте 2.2 — fig:ch2-tempa-cv, файл figures/chapter2/src_s14_fragmentation.png"),
    "s14_period": (
        "S14_Churkin_TEMPA_SC_Benchmark.pdf", 17, (84.0, 78.0, 516.0, 347.0),
        [(201.0, 116.6, 303.6, 129.6)],
        "Рис. 14 описания (PDF с. 17): период колебаний, с, в зависимости от N_SPC при "
        "K_out = 20, 10, 5; вектор. По координатам маркеров: 1,70; 2,61; 3,90; 5,71; "
        "9,51 с (K_out = 20, N_SPC = 0,5…2,5), 3,10 с (K_out = 10), 2,40 с (K_out = 5). "
        "В тексте 2.5 — fig:ch2-tempa-period, панель а"),
    "s14_ratio": (
        "S14_Churkin_TEMPA_SC_Benchmark.pdf", 17, (82.0, 408.0, 516.0, 680.0),
        [(203.6, 555.2, 305.6, 567.9)],
        "Рис. 15 описания (PDF с. 17): отношение времени пролёта к периоду колебаний в "
        "зависимости от N_SPC при K_out = 20, 10, 5; вектор. По координатам маркеров: "
        "0,647; 0,539; 0,462; 0,369; 0,242 (K_out = 20), 0,484 (K_out = 10), 0,500 "
        "(K_out = 5). В тексте 2.5 — fig:ch2-tempa-period, панель б"),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_requests():
    """Сверить рамки и маски с заявками work/chapter2/fig_requests/*.json."""
    for req_file in sorted(REQUESTS.glob("*.json")):
        for req in json.loads(req_file.read_text()):
            fname, page, rect, masks, _ = FIGURES[req["id"]]
            assert req["file"] == fname and req["page"] == page, req["id"]
            assert tuple(map(float, req["bbox"])) == rect, req["id"]
            assert [tuple(map(float, m)) for m in req.get("mask", [])] == masks, req["id"]


def main():
    check_requests()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for fid, (fname, page, rect, masks, what) in FIGURES.items():
        pdf = SRC / fname
        doc = pymupdf.open(pdf)
        pg = doc[page - 1]
        for m in masks:
            pg.draw_rect(pymupdf.Rect(*m), color=None, fill=(1, 1, 1), overlay=True)
        pix = pg.get_pixmap(dpi=DPI, clip=pymupdf.Rect(*rect))
        dst = OUT / f"src_{fid}.png"
        pix.save(dst)
        doc.close()
        manifest[fid] = dict(source=f"sources/{fname}", source_sha256=sha256(pdf),
                             pdf_page=page, bbox_pt=list(rect),
                             mask_pt=[list(m) for m in masks],
                             mask_reason=MASK_REASON_S14 if masks else None,
                             dpi=DPI, output=str(dst.relative_to(ROOT)),
                             output_sha256=sha256(dst), size_px=[pix.width, pix.height],
                             content=what)
        print(fid, pix.width, "x", pix.height)
    (OUT / "source_figures_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
