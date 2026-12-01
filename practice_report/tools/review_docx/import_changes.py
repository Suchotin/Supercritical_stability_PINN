"""Отчёт о правках в DOCX-копии ВКР: что и где перенести в LaTeX.

Находит:
  * примечания Word (автор, дата, текст, к какому фрагменту; ответы и «решённые»);
  * исправления в режиме рецензирования — w:ins, w:del (и перемещения) с контекстом;
  * правки без режима рецензирования — сравнением абзацев с исходной выгрузкой
    (выравнивание difflib по map.json), включая добавленные и удалённые абзацы.
Для каждого пункта указываются раздел ВКР и место в LaTeX (файл:строки).

Запуск (из каталога thesis/):
  /Users/suchotin/pinn/.venv/bin/python scripts/review_docx/import_changes.py review/правленый.docx
      [--map review/ВКР_для_правок_<дата>.map.json] [--outdir review]

Результат: review/<имя>.changes.md (на русском, по разделам) и review/<имя>.changes.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CONTEXT = 50
TYPE_RU = {
    "comment": "Примечание",
    "insertion": "Вставка (режим исправлений)",
    "deletion": "Удаление (режим исправлений)",
    "edit": "Правка без режима исправлений",
    "paragraph_added": "Новый абзац без режима исправлений",
    "paragraph_removed": "Удалён абзац без режима исправлений",
}
KIND_RU = {"text": "абзац", "heading": "заголовок", "equation": "формула", "where": "пояснение к формуле",
           "figure": "рисунок", "figure-caption": "подпись рисунка", "table-caption": "название таблицы",
           "table-cell": "ячейка таблицы", "list-item": "пункт списка", "bib": "запись списка источников",
           "worknote": "рабочее пояснение", "code": "листинг", "figure-explain": "подрисуночный текст",
           "table-note": "примечание к таблице"}


# ============================================================================
# Чтение правленого DOCX
# ============================================================================

@dataclass
class Change:
    kind: str                 # ins | del
    text: str
    off: int                  # смещение в исходном (orig) тексте абзаца
    author: str
    date: str
    move: bool = False
    new_paragraph: bool = False


@dataclass
class Par:
    idx: int                  # номер абзаца в правленом DOCX (канонический обход)
    ctx: dict
    orig: str = ""
    new: str = ""
    changes: list = field(default_factory=list)
    marks: list = field(default_factory=list)       # (вид, id, orig_off, new_off)
    mark_ins: C.Rev | None = None
    mark_del: C.Rev | None = None
    fmt_changes: int = 0


def analyze_paragraph(idx, p_el, ctx) -> Par:
    par = Par(idx, ctx)
    for seg in C.iter_segments(p_el):
        if seg[0] == "mark":
            par.marks.append((seg[1], seg[2], len(par.orig), len(par.new)))
            continue
        _, text, ins, dele = seg
        if ins and dele:
            continue                        # вставлено и тут же удалено
        if ins:
            _add_change(par, "ins", ins, text, len(par.orig))
            par.new += text
        elif dele:
            _add_change(par, "del", dele, text, len(par.orig))
            par.orig += text
        else:
            par.orig += text
            par.new += text
    ppr = p_el.find(C.W_PPR)
    if ppr is not None:
        rpr = ppr.find(C.W_RPR)
        if rpr is not None:
            ins, dele = rpr.find(C.W_INS), rpr.find(C.W_DEL)
            par.mark_ins = C.Rev(ins, "ins") if ins is not None else None
            par.mark_del = C.Rev(dele, "del") if dele is not None else None
    par.fmt_changes = len(p_el.findall(".//" + C.qn("w:rPrChange"))) + \
        len(p_el.findall(".//" + C.qn("w:pPrChange")))
    return par


def _add_change(par, kind, rev, text, off):
    last = par.changes[-1] if par.changes else None
    if last and last.kind == kind and last.author == rev.author and \
            ((kind == "ins" and last.off == off) or (kind == "del" and last.off + len(last.text) == off)):
        last.text += text
        return
    par.changes.append(Change(kind, text, off, rev.author, rev.date, rev.move))


@dataclass
class Unit:
    """Абзац исходного документа: правленые абзацы, склеенные по вставленным знакам абзаца."""
    pars: list
    orig: str = ""
    new: str = ""
    changes: list = field(default_factory=list)
    marks: list = field(default_factory=list)
    starts: list = field(default_factory=list)       # смещение каждого абзаца внутри orig

    @property
    def idx(self):
        return self.pars[0].idx


def build_units(pars: list[Par]) -> list[Unit]:
    """Склеить абзацы, разделённые вставленным (в режиме исправлений) знаком абзаца."""
    units: list[Unit] = []
    cur: Unit | None = None
    for par in pars:
        in_table = par.ctx.get("table") is not None
        if cur is not None and (in_table or cur.pars[-1].ctx.get("table") is not None):
            units.append(cur)
            cur = None
        if cur is None:
            cur = Unit([])
        continued = bool(cur.pars)
        base_o = len(cur.orig)
        base_n = len(cur.new) + (1 if continued else 0)
        cur.pars.append(par)
        cur.starts.append(base_o)
        cur.orig += par.orig
        cur.new += ("\n" if continued else "") + par.new
        for ch in par.changes:
            cur.changes.append(Change(ch.kind, ch.text, ch.off + base_o, ch.author, ch.date, ch.move,
                                      new_paragraph=continued and ch.kind == "ins" and ch.off == 0))
        for kind, cid, oo, no in par.marks:
            cur.marks.append((kind, cid, oo + base_o, no + base_n))
        if par.mark_ins is not None and not in_table:
            continue                        # знак абзаца вставлен: следующий абзац — продолжение
        units.append(cur)
        cur = None
    if cur is not None:
        units.append(cur)
    return units


def read_comments(z: zipfile.ZipFile) -> dict[str, dict]:
    res: dict[str, dict] = {}
    names = set(z.namelist())
    if "word/comments.xml" not in names:
        return res
    root = etree.fromstring(z.read("word/comments.xml"))
    para_to_id = {}
    for c in root.findall(C.qn("w:comment")):
        cid = c.get(C.qn("w:id"))
        paras = c.findall(".//" + C.W_P)
        text = "\n".join(C.node_text(p) for p in paras).strip()
        res[cid] = {"id": cid, "author": c.get(C.qn("w:author")) or "", "date": c.get(C.qn("w:date")) or "",
                    "initials": c.get(C.qn("w:initials")) or "", "text": text}
        for p in paras:
            pid = p.get(C.qn("w14:paraId"))
            if pid:
                para_to_id[pid] = cid
    if "word/commentsExtended.xml" in names:
        ext = etree.fromstring(z.read("word/commentsExtended.xml"))
        for ce in ext.findall(C.qn("w15:commentEx")):
            cid = para_to_id.get(ce.get(C.qn("w15:paraId")))
            if cid is None:
                continue
            parent = ce.get(C.qn("w15:paraIdParent"))
            if parent and parent in para_to_id:
                res[cid]["reply_to"] = para_to_id[parent]
            if ce.get(C.qn("w15:done")) == "1":
                res[cid]["resolved"] = True
    return res


# ============================================================================
# Карта выгрузки
# ============================================================================

def find_map(docx: Path, keywords: str, orig_texts: set[str]) -> Path | None:
    dirs = [docx.parent, C.REVIEW_DIR]
    m = re.search(r"review-map:(\S+\.map\.json)", keywords or "")
    if m:
        for d in dirs:
            if (d / m.group(1)).exists():
                return d / m.group(1)
    for d in dirs:
        cand = d / (docx.stem + ".map.json")
        if cand.exists():
            return cand
    best, best_score = None, 0.0
    for cand in sorted(set(p for d in dirs if d.exists() for p in d.glob("*.map.json"))):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        texts = [C.norm_text(e["text"]) for e in data.get("paragraphs", []) if e["text"].strip()]
        if not texts:
            continue
        score = sum(1 for t in texts if t in orig_texts) / len(texts)
        if score > best_score:
            best, best_score = cand, score
    return best if best_score >= 0.3 else None


# ============================================================================
# Сопоставление с картой
# ============================================================================

def align(map_texts: list[str], unit_texts: list[str]):
    """Пары (i карты, j единицы); None — нет пары."""
    sm = difflib.SequenceMatcher(None, map_texts, unit_texts, autojunk=False)
    pairs = []
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag == "equal":
            pairs.extend((a1 + k, b1 + k) for k in range(a2 - a1))
        elif tag == "delete":
            pairs.extend((i, None) for i in range(a1, a2))
        elif tag == "insert":
            pairs.extend((None, j) for j in range(b1, b2))
        else:
            pairs.extend(_pair_similar(map_texts, unit_texts, a1, a2, b1, b2))
    return pairs


def _pair_similar(A, B, a1, a2, b1, b2):
    """Внутри блока замены: монотонное сопоставление по сходству (ДП), порог 0.5."""
    n, m = a2 - a1, b2 - b1
    sim = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            a, b = A[a1 + i], B[b1 + j]
            if not a and not b:
                sim[i][j] = 1.0
                continue
            s = difflib.SequenceMatcher(None, a, b, autojunk=False)
            sim[i][j] = s.ratio() if s.quick_ratio() >= 0.5 else 0.0
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            take = best[i + 1][j + 1] + sim[i][j] if sim[i][j] >= 0.5 else -1
            best[i][j] = max(best[i + 1][j], best[i][j + 1], take)
    out, i, j = [], 0, 0
    while i < n and j < m:
        if sim[i][j] >= 0.5 and best[i][j] == best[i + 1][j + 1] + sim[i][j]:
            out.append((a1 + i, b1 + j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            out.append((a1 + i, None))
            i += 1
        else:
            out.append((None, b1 + j))
            j += 1
    out.extend((a1 + k, None) for k in range(i, n))
    out.extend((None, b1 + k) for k in range(j, m))
    return out


def offset_mapper(src: str, dst: str):
    """Функция: смещение в src -> смещение в dst (по совпадающим блокам)."""
    if src == dst:
        return lambda k: k
    blocks = difflib.SequenceMatcher(None, src, dst, autojunk=False).get_matching_blocks()

    def f(k):
        for a, b, size in blocks:
            if a <= k < a + size:
                return b + (k - a)
            if k < a:
                return b
        return len(dst)
    return f


def token_diff(old: str, new: str):
    """Правки по словам: [(a0, a1, b0, b1)] — диапазоны символов в old и new."""
    ta, tb = C.tokenize(old), C.tokenize(new)
    sm = difflib.SequenceMatcher(None, [t[0] for t in ta], [t[0] for t in tb], autojunk=False)
    res = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        a0 = ta[i1][1] if i1 < len(ta) else len(old)
        a1 = ta[i2 - 1][2] if i2 > i1 else a0
        b0 = tb[j1][1] if j1 < len(tb) else len(new)
        b1 = tb[j2 - 1][2] if j2 > j1 else b0
        # Чистая вставка или удаление: вместе с пробелом перед словами, чтобы
        # фрагмент можно было перенести в LaTeX буквально.
        if i2 == i1:
            a0 = a1 = ta[i1 - 1][2] if i1 > 0 else 0
            b0 = tb[j1 - 1][2] if j1 > 0 else 0
            if j1 == 0 and j2 < len(tb):          # в начале абзаца — с пробелом после
                b1 = tb[j2][1]
        elif j2 == j1:
            b0 = b1 = tb[j1 - 1][2] if j1 > 0 else 0
            a0 = ta[i1 - 1][2] if i1 > 0 else 0
            if i1 == 0 and i2 < len(ta):
                a1 = ta[i2][1]
        res.append((a0, a1, b0, b1))
    return res


def ctx_before(text: str, k: int) -> str:
    s = text[max(0, k - CONTEXT):k]
    return ("…" if k > CONTEXT else "") + s.replace("\n", " ⏎ ")


def ctx_after(text: str, k: int) -> str:
    s = text[k:k + CONTEXT]
    return s.replace("\n", " ⏎ ") + ("…" if k + CONTEXT < len(text) else "")


# ============================================================================
# Главная функция
# ============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description="Отчёт о правках в DOCX-копии ВКР")
    ap.add_argument("docx", type=Path, help="правленый DOCX")
    ap.add_argument("--map", type=Path, help="map.json исходной выгрузки (иначе ищется автоматически)")
    ap.add_argument("--outdir", type=Path, default=C.REVIEW_DIR, help="куда писать .changes.md/.json")
    args = ap.parse_args(argv)

    docx = args.docx.resolve()
    z = zipfile.ZipFile(docx)
    root = etree.fromstring(z.read("word/document.xml"))
    body = root.find(C.W_BODY)
    keywords = ""
    if "docProps/core.xml" in z.namelist():
        core = etree.fromstring(z.read("docProps/core.xml"))
        kw = core.find("{http://schemas.openxmlformats.org/package/2006/metadata/core-properties}keywords")
        keywords = kw.text if kw is not None and kw.text else ""

    pars = [analyze_paragraph(k, p, ctx) for k, (p, ctx) in enumerate(C.iter_paragraphs(body))]
    units = build_units(pars)
    unit_norm = [C.norm_text(u.orig) for u in units]

    map_path = args.map or find_map(docx, keywords, set(unit_norm))
    if map_path is None or not Path(map_path).exists():
        sys.exit("не найдена карта выгрузки (*.map.json); укажите её через --map")
    mp = json.loads(Path(map_path).read_text(encoding="utf-8"))
    entries = mp["paragraphs"]
    warnings = []
    for rel, info in mp.get("sources", {}).items():
        path = C.ROOT / rel
        if not path.exists():
            warnings.append(f"{rel} больше не существует")
        elif hashlib.sha1(path.read_bytes()).hexdigest() != info["sha1"]:
            warnings.append(f"{rel} изменён после выгрузки — номера строк могут быть сдвинуты; "
                            "сверяйтесь с контекстом")

    # Абзацы, целиком вставленные в режиме исправлений, в исходном документе отсутствуют.
    real = [k for k, u in enumerate(units) if not (u.orig == "" and u.new.strip() and u.changes)]
    pairs = align([C.norm_text(e["text"]) for e in entries], [unit_norm[k] for k in real])
    unit_to_map: dict[int, int] = {}
    last_map_for_unit: dict[int, int | None] = {}
    prev_map = None
    events: list[dict] = []
    order = 0

    def location(entry, a=None, b=None):
        lines = None
        if entry is None:
            return None, None
        if a is not None and entry.get("src") and entry["kind"] not in ("equation", "figure", "bib"):
            lines = C.lines_between(entry["src"], a, a if b is None else b)
        return lines or entry["lines"], entry

    def add_event(ev, entry, lines, sort_key):
        nonlocal order
        order += 1
        ev.update({
            "file": entry["file"] if entry else None,
            "lines": lines,
            "location": C.fmt_lines(entry["file"], lines) if entry else None,
            "paragraph_lines": entry["lines"] if entry else None,
            "map_paragraph": entry["i"] if entry else None,
            "paragraph_kind": entry["kind"] if entry else None,
            "part": entry["part"] if entry else "",
            "section": entry["section"] if entry else "",
            "section_title": entry["section_title"] if entry else "",
            "_sort": (sort_key, order),
        })
        events.append(ev)

    # сопоставленные пары и правки без режима исправлений
    for mi, uj in pairs:
        u_index = real[uj] if uj is not None else None
        if mi is not None and u_index is not None:
            unit_to_map[u_index] = mi
            prev_map = mi
            entry, unit = entries[mi], units[u_index]
            if C.norm_text(entry["text"]) != C.norm_text(unit.orig):
                for a0, a1, b0, b1 in token_diff(entry["text"], unit.orig):
                    lines, _ = location(entry, a0, max(a1, a0 + 1))
                    ev = {"type": "edit", "tracked": False,
                          "deleted": entry["text"][a0:a1], "inserted": unit.orig[b0:b1],
                          "before": ctx_before(entry["text"], a0), "after": ctx_after(entry["text"], a1),
                          "docx_paragraph": unit.idx}
                    add_event(ev, entry, lines, (unit.idx, b0))
        elif mi is not None:
            entry = entries[mi]
            ev = {"type": "paragraph_removed", "tracked": False, "deleted": entry["text"],
                  "docx_paragraph": None}
            anchor_idx = units[unit_to_map_inv(unit_to_map, mi - 1)].idx if mi > 0 and \
                unit_to_map_inv(unit_to_map, mi - 1) is not None else -1
            add_event(ev, entry, entry["lines"], (anchor_idx, 10 ** 9))
        else:
            unit = units[u_index]
            entry = entries[prev_map] if prev_map is not None else None
            last_map_for_unit[u_index] = prev_map
            text = unit.new if unit.new.strip() else unit.orig
            ev = {"type": "paragraph_added", "tracked": False, "inserted": text,
                  "docx_paragraph": unit.idx, "after_paragraph": entry["start"] if entry else None}
            add_event(ev, entry, entry["lines"][-1:] * 2 if entry else None, (unit.idx, 0))

    # абзацы, целиком вставленные в режиме исправлений, — привязать к предыдущему
    prev = None
    for k, u in enumerate(units):
        if k in unit_to_map:
            prev = unit_to_map[k]
        elif k not in real:
            last_map_for_unit[k] = prev

    # исправления в режиме рецензирования
    for k, unit in enumerate(units):
        mi = unit_to_map.get(k)
        entry = entries[mi] if mi is not None else (entries[last_map_for_unit[k]]
                                                    if last_map_for_unit.get(k) is not None else None)
        to_map = offset_mapper(unit.orig, entry["text"]) if mi is not None else None
        for ch in unit.changes:
            if mi is not None:
                a = to_map(ch.off)
                b = to_map(ch.off + len(ch.text)) if ch.kind == "del" else a
                lines, _ = location(entry, a, max(b, a + 1))
            else:
                lines = entry["lines"][-1:] * 2 if entry else None
            ev = {"type": "insertion" if ch.kind == "ins" else "deletion", "tracked": True,
                  "author": ch.author, "date": ch.date,
                  ("inserted" if ch.kind == "ins" else "deleted"): ch.text,
                  "before": ctx_before(unit.orig, ch.off),
                  "after": ctx_after(unit.orig, ch.off + (len(ch.text) if ch.kind == "del" else 0)),
                  "docx_paragraph": unit.idx}
            if ch.move:
                ev["moved"] = True
            if ch.new_paragraph or mi is None:
                ev["new_paragraph"] = True
            add_event(ev, entry, lines, (unit.idx, ch.off))

    # примечания
    comments = read_comments(z)
    positions: dict[str, dict] = {}
    for k, unit in enumerate(units):
        for kind, cid, oo, no in unit.marks:
            positions.setdefault(cid, {})
            positions[cid].setdefault(kind, (k, oo, no))
    for cid, info in comments.items():
        pos = positions.get(cid, {})
        start = pos.get("start") or pos.get("ref")
        end = pos.get("end") or start
        anchor = ""
        if start and end:
            (ks, so, sn), (ke, eo, en) = start, end
            if ks == ke:
                anchor = units[ks].new[sn:en] or units[ks].orig[so:eo]
            else:
                anchor = units[ks].new[sn:] + " … " + units[ke].new[:en]
        entry, lines, a = None, None, 0
        if start:
            ks, so, _ = start
            mi = unit_to_map.get(ks, last_map_for_unit.get(ks))
            if mi is not None:
                entry = entries[mi]
                a = offset_mapper(units[ks].orig, entry["text"])(so) if ks in unit_to_map else 0
                e_off = a + max(len(anchor), 1)
                lines, _ = location(entry, a, e_off)
        ev = {"type": "comment", "tracked": False, "author": info["author"], "date": info["date"],
              "text": info["text"], "anchor": anchor.strip(), "comment_id": cid,
              "docx_paragraph": units[start[0]].idx if start else None}
        if info.get("reply_to"):
            ev["reply_to"] = info["reply_to"]
        if info.get("resolved"):
            ev["resolved"] = True
        add_event(ev, entry, lines, (units[start[0]].idx if start else 10 ** 9, start[1] if start else 0))

    events.sort(key=lambda e: e["_sort"])
    for n, ev in enumerate(events, 1):
        ev["n"] = n
        del ev["_sort"]
    fmt = sum(p.fmt_changes for p in pars)

    summary = {t: sum(1 for e in events if e["type"] == t) for t in TYPE_RU}
    out_md = args.outdir / (docx.stem + ".changes.md")
    out_json = args.outdir / (docx.stem + ".changes.json")
    args.outdir.mkdir(parents=True, exist_ok=True)
    data = {
        "docx": str(docx), "map": str(Path(map_path).resolve()), "map_created": mp.get("created"),
        "generated": dt.datetime.now().replace(microsecond=0).isoformat(),
        "summary": summary, "format_changes": fmt, "warnings": warnings, "items": events,
    }
    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    out_md.write_text(render_md(docx, Path(map_path), mp, events, summary, fmt, warnings), encoding="utf-8")
    print(f"Правки: {out_md}\nJSON:   {out_json}")
    print("Итого: " + "; ".join(f"{TYPE_RU[t].lower()} — {n}" for t, n in summary.items() if n) if events
          else "Правок не найдено.")
    for w in warnings:
        print("Внимание: " + w)
    return data


def unit_to_map_inv(unit_to_map: dict, mi: int):
    for u, m in unit_to_map.items():
        if m == mi:
            return u
    return None


def _q(s: str) -> str:
    s = (s or "").replace("\n", " ⏎ ").replace("\t", " ")
    return "«" + s + "»"


def _date(s: str) -> str:
    if not s:
        return ""
    try:
        d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return d.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return s


def render_md(docx: Path, map_path: Path, mp: dict, events, summary, fmt, warnings) -> str:
    rel = lambda p: str(p.relative_to(C.ROOT)) if p.is_relative_to(C.ROOT) else str(p)  # noqa: E731
    lines = [f"# Правки из «{docx.name}»", ""]
    lines.append(f"- Разобран файл: `{rel(docx)}`")
    lines.append(f"- Исходная выгрузка: `{rel(map_path.resolve())}` ({mp.get('docx')}, {mp.get('created', '')})")
    lines.append(f"- Отчёт составлен: {dt.datetime.now():%Y-%m-%d %H:%M}")
    counts = "; ".join(f"{TYPE_RU[t].lower()} — {n}" for t, n in summary.items() if n) or "правок нет"
    lines.append(f"- Найдено: {counts}")
    if fmt:
        lines.append(f"- Изменений только оформления (шрифт, абзац) в режиме исправлений: {fmt}; "
                     "в LaTeX не переносятся")
    for w in warnings:
        lines.append(f"- **Внимание:** {w}")
    lines += ["", "Word-файл — копия для рецензирования. Источник истины — LaTeX: правки переносятся "
              "в указанные места `parts/*.tex`, после чего выпускается новая версия DOCX.", ""]
    cur_part = cur_sec = None
    for ev in events:
        part = ev["part"] or "Без привязки к разделу"
        if part != cur_part:
            lines += [f"## {part}", ""]
            cur_part, cur_sec = part, None
        sec = ev["section_title"]
        if sec and sec != part and sec != cur_sec:
            lines += [f"### {sec}", ""]
            cur_sec = sec
        who = ", ".join(x for x in (ev.get("author"), _date(ev.get("date", ""))) if x)
        head = f"{ev['n']}. **{TYPE_RU[ev['type']]}**" + (f" ({who})" if who else "")
        if ev.get("location"):
            head += f" — `{ev['location']}`"
            if ev.get("paragraph_lines") and ev["lines"] != ev["paragraph_lines"]:
                head += f" (абзац {C.fmt_lines('', ev['paragraph_lines']).lstrip(':')})"
        kind = KIND_RU.get(ev.get("paragraph_kind") or "", "")
        if kind and kind != "абзац":
            head += f"; {kind}"
        lines.append(head)
        t = ev["type"]
        if t == "comment":
            if ev.get("reply_to"):
                lines.append(f"   - Ответ на примечание #{ev['reply_to']}")
            if ev.get("resolved"):
                lines.append("   - Отмечено как решённое")
            lines.append(f"   - К фрагменту: {_q(ev['anchor'])}" if ev.get("anchor") else
                         "   - Без выделенного фрагмента")
            lines.append(f"   - Текст: {_q(ev['text'])}")
        elif t in ("insertion", "deletion"):
            if t == "insertion":
                lines.append(f"   - Вставлено: {_q(ev['inserted'])}" + (" (новый абзац)" if ev.get("new_paragraph") else ""))
                lines.append(f"   - Место: {_q(ev['before'] + '[+' + ev['inserted'] + '+]' + ev['after'])}")
            else:
                lines.append(f"   - Удалено: {_q(ev['deleted'])}")
                lines.append(f"   - Место: {_q(ev['before'] + '[−' + ev['deleted'] + '−]' + ev['after'])}")
            if ev.get("moved"):
                lines.append("   - Перемещение текста (Word отмечает его как удаление и вставку)")
        elif t == "edit":
            if ev["deleted"] and ev["inserted"]:
                lines.append(f"   - Было: {_q(ev['deleted'])}")
                lines.append(f"   - Стало: {_q(ev['inserted'])}")
            elif ev["deleted"]:
                lines.append(f"   - Удалено: {_q(ev['deleted'])}")
            else:
                lines.append(f"   - Добавлено: {_q(ev['inserted'])}")
            mid = ("[−" + ev["deleted"] + "−]" if ev["deleted"] else "") + \
                  ("[+" + ev["inserted"] + "+]" if ev["inserted"] else "")
            lines.append(f"   - Место: {_q(ev['before'] + mid + ev['after'])}")
            if ev.get("paragraph_kind") == "equation":
                lines.append("   - Правка внутри формулы: сверить с исходным LaTeX вручную")
        elif t == "paragraph_added":
            lines.append(f"   - Текст: {_q(ev['inserted'])}")
            if ev.get("after_paragraph"):
                lines.append(f"   - После абзаца: {_q(ev['after_paragraph'])}")
        elif t == "paragraph_removed":
            lines.append(f"   - Удалён текст: {_q(ev['deleted'])}")
        lines.append("")
    if not events:
        lines.append("Правок не найдено.")
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    main()
