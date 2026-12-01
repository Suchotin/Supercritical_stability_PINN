"""Вырезка заимствованных рисунков главы 1 из PDF-источников библиотеки sources/.

Рисунки сохраняются растром (PNG, 400 dpi): в итоговый PDF ВКР не попадает
извлекаемый текст исходных страниц. Для каждого рисунка в манифест записываются
исходный файл и его SHA-256, страница PDF (с 1), рамка в пунктах (начало координат —
левый верхний угол страницы), разрешение и SHA-256 результата.

Запуск (окружение проекта, pymupdf установлен 27.09.2026):
    /Users/suchotin/pinn/.venv/bin/python scripts/extract_ch1_source_figures.py
Результат: figures/chapter1/src_*.png и figures/chapter1/source_figures_manifest.json.
"""
import hashlib
import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sources"
OUT = ROOT / "figures" / "chapter1"
DPI = 400

# id: (файл источника, страница PDF, (x0, y0, x1, y1) в pt, что показано)
FIGURES = {
    "pino_scheme": ("S18_Li_2023_PINO_arXiv_2111.03794v4.pdf", 3, (72.0, 72.0, 540.0, 240.0),
        "Рис. 2 препринта PINO: архитектура нейронного оператора (подъём P, L блоков интегральный оператор + нелинейность, проекция Q), функционал по данным и невязка уравнения через производные по цепному правилу; в тексте 1.5.1 — fig:ch1-alt-pino, файл figures/chapter1/src_pino_scheme.png"),
    "hurley_lstm_forecast": ("S11_Hurley_Duarte_2025_Recurrent_DWO.pdf", 5, (309.0, 471.0, 556.0, 726.0),
        "Рис. 7 статьи Hurley–Duarte: прогноз массового расхода LSTM при изменяющемся колебательном режиме (опыт 407.01), вверху 890–1110 с, внизу 1088–1103 с, прогноз против эксперимента; в тексте 1.5.2 — fig:ch1-alt-rnn, файл figures/chapter1/src_hurley_lstm_forecast.png"),
    "neurosem_scheme": ("S17_Shukla_2024_NeuroSEM_arXiv_2407.21217v2.pdf", 3, (90.0, 69.0, 518.0, 245.0),
        "Рис. 1 препринта NeuroSEM: сопряжение PINN и классического решателя X (объёмная сила, скорость переноса, граничные условия), сильные стороны сети и решателя; в тексте 1.5.2 — fig:ch1-alt-neurosem, файл figures/chapter1/src_neurosem_scheme.png"),
    "cpinn_points": ("S03_Jagtap_2020_cPINN_Journal.pdf", 5, (131.0, 294.0, 409.0, 514.0),
        "Рис. 2 cPINN: обучающие точки, точки невязки и интерфейсные точки в PINN (вверху) и cPINN (внизу), подобласти выделены цветом; вектор; рамка из конспекта S03"),
    "xpinn_average_interface": ("S05_Jagtap_2020_XPINN_Journal.pdf", 11, (95.0, 109.0, 463.0, 267.0),
        "Рис. 2 XPINN (печатная с. 2012): условие среднего на интерфейсе — непрерывная (a) и разрывная (b) функция u(x), интерфейс между подобластями 1 и 2, среднее значение; растр; рамка из конспекта S05"),
    "xpinn_spacetime_burgers": ("S05_Jagtap_2020_XPINN_Journal.pdf", 25, (120.0, 109.0, 437.0, 250.0),
        "Рис. 12 XPINN (печатная с. 2026): пространственно-временное разбиение для уравнения Бюргерса — точки невязки двух подобластей, интерфейс в форме дельфина, начальные и граничные данные; растр; рамка из конспекта S05"),
    "ftpinn_scheme": ("S04_Chen_2026_FT_PINN.pdf", 4, (40.0, 428.0, 555.0, 728.0),
        "Рис. 2 FT-PINN: схема метода — отрезки времени, нормировка времени, фурье-отображение, общая сеть, произведения компонент, жёсткое граничное условие, функционал, передача конечного состояния; рамка из конспекта S04"),
    "causal_weights": ("S06_Wang_2022_Causal_PINN_arXiv_2203.07404v1.pdf", 7, (92.0, 318.0, 520.0, 423.0),
        "Рис. 4 причинного обучения (Allen–Cahn): сходимость L_ic и L_r, невязка L(t,θ) по времени и временные веса w на итерациях 0…3·10^5; вектор; рамка из конспекта S06"),
    "t09_phase_diagrams": ("Deev_Yadernye_reaktory_s_vodoy_sverkhkriticheskogo_davleniya_2015.pdf", 12, (72.0, 312.0, 352.0, 415.0),
        "Рис. 1.1 T09 (Деев и др., 2015, с. 12): фазовые диаграммы воды в плоскостях p, t (а) и E, i при 24,5 МПа (б): линия равновесия фаз, критические изотерма и изобара, изоэнтальпы 1500 и 3000 кДж/кг, линия максимальной теплоёмкости, критическая точка K, области жидкости, газа, псевдожидкости и псевдогаза; вектор. Используется в 1.1.1 как fig:ch1-ph-phase, файл figures/chapter1/src_t09_phase_diagrams.png"),
    "t09_ledinegg": ("Deev_Yadernye_reaktory_s_vodoy_sverkhkriticheskogo_davleniya_2015.pdf", 20, (48.0, 162.0, 179.0, 257.0),
        "Рис. 1.4 T09 (с. 20): неустойчивость Лединегга, гидродинамическая характеристика канала Δp(G): 1 — без дроссельной шайбы (немонотонная), 2 — с дроссельной шайбой на входе; растр 254×183 px. Используется в 1.1.3 как fig:ch1-ph-ledinegg, файл figures/chapter1/src_t09_ledinegg.png"),
    "s08_map": ("S08_Ambrosini_2011_Flow_Stability.pdf", 6, (138.0, 66.0, 449.0, 438.0),
        "Fig. 2 (с. 620): опорная карта устойчивости вертикального канала, K_in = K_out = 20 (Λ = 7, Fr = 0,03, C_max = 0,9, 48 узлов); обе панели: (a) изолинии z_R с границей z_R = 0, области Ledinegg Instability и Density wave oscillations, полоса экстраполированных свойств; (b) изолинии T_trans/T. Используется в 1.1.3 как fig:ch1-ph-map, файл figures/chapter1/src_s08_map.png"),
    "s08_relap_trends": ("S08_Ambrosini_2011_Flow_Stability.pdf", 8, (130.0, 65.0, 455.0, 260.0),
        "Fig. 6 (с. 622): RELAP5/MOD3.3, временной ход N_TPC при медленном росте мощности, вертикальный канал, K_in = K_out = 20, N_SPC = 0,5…3,0; подписаны пороги 2,94; 2,71; 2,89; 3,27; 3,76; 3,01. Используется в 1.2.2 как fig:ch1-ph-trends, файл figures/chapter1/src_s08_relap_trends.png"),
    "s08_relap_vs_linear": ("S08_Ambrosini_2011_Flow_Stability.pdf", 8, (133.0, 294.0, 452.0, 463.0),
        "Fig. 7 (с. 622): пороги RELAP5/MOD3.3 (маркеры) и границы устойчивости линейной модели для K_out = 20, 10, 5, 2 (сплошные — 48 узлов, штриховые — 96 узлов), метка Difficult to define, полоса экстраполированных свойств. Используется в 1.2.2 как fig:ch1-ph-relap-linear (ссылки также из 1.1.3), файл figures/chapter1/src_s08_relap_vs_linear.png"),
    "s08_nodes": ("S08_Ambrosini_2011_Flow_Stability.pdf", 10, (138.0, 494.5, 449.0, 667.0),
        "Fig. 11 (с. 624): влияние числа осевых узлов (24, 48, 96) на границу устойчивости, вертикальный канал с водой, K_in = 20, K_out = 2 (Λ = 7, Fr = 0,03, C_max = 0,9); маркеры RELAP5 на тех же сетках, фон — изолинии z_R. Используется в 1.2.2 как fig:ch1-ph-nodes, файл figures/chapter1/src_s08_nodes.png"),
    "cai_pinn_scheme": ("S15_Cai_2021_Heat_Transfer_Journal.pdf", 3, (92.0, 42.0, 379.0, 197.0),
        "Рис. 1(a) статьи Cai et al. (2021), только панель (a): схема PINN для уравнения теплопроводности — полносвязная сеть (t, x → u), операторы I, ∂t, ∂x, ∂xx, невязки граничных, начальных условий и уравнения, функционал L = Lr + Lb + L0, обратное распространение; в тексте 1.3.1 — fig:ch1-pinn-scheme, файл figures/chapter1/src_cai_pinn_scheme.png"),
    "wang_grad_hist": ("S21_Wang_2020_Gradient_Pathologies_arXiv_2001.04536v1.pdf", 6, (115.0, 148.0, 497.0, 602.0),
        "Рис. 3 препринта Wang, Teng, Perdikaris (2020): гистограммы градиентов граничного слагаемого и невязки по слоям 1–4 обычной PINN для уравнения Пуассона с решением sin(Cx), панели (a) C = 1, (b) C = 2, (c) C = 4; в тексте 1.3.2 — fig:ch1-pinn-grad-hist, файл figures/chapter1/src_wang_grad_hist.png"),
    "krishnapriyan_convection": ("S07_Krishnapriyan_2021_Failure_Modes_arXiv_2109.01050v2.pdf", 5, (108.0, 66.0, 546.0, 191.0),
        "Рис. 1 препринта Krishnapriyan et al. (2021): (a) относительная и абсолютная ошибки PINN в задаче переноса в зависимости от β; (b) точное решение при β = 30; (c) решение PINN при β = 30 (почти постоянное поле после t ≈ 0,1–0,2); в тексте 1.3.3 — fig:ch1-pinn-convection, файл figures/chapter1/src_krishnapriyan_convection.png"),
    "chen_collapse": ("S04_Chen_2026_FT_PINN.pdf", 8, (126.0, 53.0, 470.0, 483.0),
        "Рис. 3 статьи Chen et al. (2026, FT-PINN): перемещение панели W(τ) в точке ξ = 0,7; (a) эталон и обычная PINN, MscaleDNN, ST-MFF-PINN, затухающие к нулю; (b) эталон и последовательный AT-PINN-HC; (c) эталон и FT-PINN; в тексте 1.3.3 — fig:ch1-pinn-collapse, файл figures/chapter1/src_chen_collapse.png"),
    "tecdoc_vver_skd_base": ("S28_IAEA_TECDOC_1746_2014_SCWR_Heat_Transfer_and_Code_Testing.pdf", 307, (135.0, 186.0, 465.0, 399.5),
        "Fig. 8.24 TECDOC-1746 (с. 294, п. 8.5.1, расчёты ОКБ «ГИДРОПРЕСС» по программе ТЕМПА-СК): карта устойчивости течения теплоносителя в ТВС ВВЭР СКД, исходный вариант; область рабочих параметров пересекается с областью неустойчивого течения; без подписи рисунка. Используется в 1.1.3 как панель а) рис. fig:ch1-vver-skd-map (файл src_tecdoc_vver_skd_maps.png)"),
    "tecdoc_vver_skd_throttling": ("S28_IAEA_TECDOC_1746_2014_SCWR_Heat_Transfer_and_Code_Testing.pdf", 307, (135.0, 437.0, 465.0, 651.0),
        "Fig. 8.25 TECDOC-1746 (с. 294): та же карта с дополнительным дросселированием на входе ТВС — пересечения нет; без подписи рисунка. Используется в 1.1.3 как панель б) рис. fig:ch1-vver-skd-map"),
}
# Оригинальные рисунки, совмещённые на одном поле с подписями панелей а), б) (по указанию автора 10.10.2026: рисунки
# не перерисовывать, брать оригиналы, допускается совместить и подписать): id результата -> (id панелей, подписи).
COMPOSITES = {
    "tecdoc_vver_skd_maps": (("tecdoc_vver_skd_base", "tecdoc_vver_skd_throttling"), ("а)", "б)")),
}
FONT = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"


def compose(cid, parts, labels, manifest):
    """Панели рядом на белом поле, под каждой — подпись а), б) шрифтом Times New Roman."""
    from PIL import Image, ImageDraw, ImageFont
    ims = [Image.open(OUT / f"src_{p}.png").convert("RGB") for p in parts]
    h = max(im.height for im in ims)
    gap = int(0.25 * DPI)                      # 0,25 дюйма между панелями
    size = int(12 / 72 * DPI * 1.05)           # кегль около 12 пт при ширине рисунка, близкой к исходной
    font = ImageFont.truetype(FONT, size)
    lab_h = int(size * 1.6)
    W = sum(im.width for im in ims) + gap * (len(ims) - 1)
    canvas = Image.new("RGB", (W, h + lab_h), "white")
    draw = ImageDraw.Draw(canvas)
    x = 0
    for im, lab in zip(ims, labels):
        canvas.paste(im, (x, 0))
        tw = draw.textlength(lab, font=font)
        draw.text((x + (im.width - tw) / 2, h + int(size * 0.25)), lab, fill="black", font=font)
        x += im.width + gap
    dst = OUT / f"src_{cid}.png"
    canvas.save(dst, dpi=(DPI, DPI))
    manifest[cid] = dict(composite_of=list(parts), labels=list(labels), output=str(dst.relative_to(ROOT)),
                         output_sha256=sha256(dst), size_px=[canvas.width, canvas.height],
                         content="оригинальные рисунки, совмещённые на одном поле; содержание панелей не изменено")
    print(cid, canvas.width, "x", canvas.height)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for fid, (fname, page, rect, what) in FIGURES.items():
        pdf = SRC / fname
        doc = pymupdf.open(pdf)
        pix = doc[page - 1].get_pixmap(dpi=DPI, clip=pymupdf.Rect(*rect))
        dst = OUT / f"src_{fid}.png"
        pix.save(dst)
        manifest[fid] = dict(source=f"sources/{fname}", source_sha256=sha256(pdf),
                             pdf_page=page, bbox_pt=list(rect), dpi=DPI,
                             output=str(dst.relative_to(ROOT)), output_sha256=sha256(dst),
                             size_px=[pix.width, pix.height], content=what)
        print(fid, pix.width, "x", pix.height)
    for cid, (parts, labels) in COMPOSITES.items():
        compose(cid, parts, labels, manifest)
    (OUT / "source_figures_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
