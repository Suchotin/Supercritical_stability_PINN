#!/usr/bin/env python3
"""Minimal HTML -> text converter (stdlib only). Marks images as [IMG:src]."""
import sys
import re
from html.parser import HTMLParser

BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6",
         "table", "section", "article", "header", "footer", "ul", "ol", "dd", "dt", "pre"}
SKIP = {"script", "style", "noscript", "svg", "head"}


class P(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
            return
        if tag in BLOCK:
            self.out.append("\n")
        if tag in ("td", "th"):
            self.out.append(" | ")
        if tag == "img" and not self.skip:
            a = dict(attrs)
            self.out.append(" [IMG:%s] " % (a.get("src", "")[-60:]))

    def handle_endtag(self, tag):
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
            return
        if tag in BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def main(path, enc=None):
    raw = open(path, "rb").read()
    text = None
    m = re.search(rb'charset=["\']?([A-Za-z0-9_\-]+)', raw[:4000])
    cands = ([enc] if enc else []) + ([m.group(1).decode()] if m else []) + ["utf-8-sig", "cp1251"]
    for e in cands:
        try:
            text = raw.decode(e)
            break
        except Exception:
            continue
    if text is None:
        text = raw.decode(cands[0] if cands else "utf-8", errors="replace")
    p = P()
    p.feed(text)
    s = "".join(p.out)
    s = s.replace("\r", "")
    s = re.sub(r"[ \t\xa0]+", " ", s)
    s = re.sub(r"\n[ \t]+", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    sys.stdout.write(s.strip() + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
