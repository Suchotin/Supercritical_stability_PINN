"""Narrow repair of inherited Word math defects observed in render_v1.

Called by the main document builder before saving. Does not read/write files.
No equation is replaced by an image; semantic symbols and indices are retained.
"""
from copy import deepcopy
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def _txt(element):
    tags = {qn('w:t'), qn('m:t')}
    return ''.join((e.text or '') for e in element.iter() if e.tag in tags)


def fix_existing_math(doc):
    report = {'script_runs_split': 0, 'empty_star_bases': 0,
              'integrands_repaired': 0, 'alignment_markers_removed': 0}
    root = doc._element

    # The source put '+N[', 'L(' and 'F(' in a single script-style math run.
    # LibreOffice's math importer treats punctuation in that run as malformed.
    # Split it into symbols, keeping script font only on actual letters.
    for run in list(root.xpath('.//m:r[m:rPr/m:scr]')):
        text_node = run.find(qn('m:t'))
        text = '' if text_node is None else (text_node.text or '')
        if text not in ('+N[', 'L(', 'F('):
            continue
        parent = run.getparent()
        at = parent.index(run)
        for char in text:
            part = deepcopy(run)
            part.find(qn('m:t')).text = char
            if not char.isalpha():
                for script in list(part.findall(qn('m:rPr') + '/' + qn('m:scr'))):
                    script.getparent().remove(script)
            parent.insert(at, part)
            at += 1
        parent.remove(run)
        report['script_runs_split'] += 1

    # Three source constructions used an invisible base with superscript '*':
    # the glossary marker and two footnote markers in boundary-condition table.
    # A literal star has the same intended role and no editable empty placeholder.
    for item in list(root.xpath('.//m:sSup')):
        base, exponent = item.find(qn('m:e')), item.find(qn('m:sup'))
        if base is None or exponent is None:
            continue
        if _txt(base).strip(' \t\n\r\u200b') or _txt(exponent) != '*':
            continue
        run = OxmlElement('m:r')
        text = OxmlElement('m:t'); text.text = '*'; run.append(text)
        parent = item.getparent(); parent.replace(item, run)
        report['empty_star_bases'] += 1

    for paragraph in root.xpath('.//w:p'):
        value = _txt(paragraph)
        # Literal '&' is an inherited LaTeX alignment token, not a model symbol.
        if any(label in value for label in ('(1.3)', '(2.3)', '(2.6)')):
            for token in paragraph.xpath('.//m:t'):
                if token.text and '&' in token.text:
                    report['alignment_markers_removed'] += token.text.count('&')
                    token.text = token.text.replace('&', '')
                    if not token.text:
                        run = token.getparent()
                        if run.tag == qn('m:r'):
                            run.getparent().remove(run)

        if '(2.5)' not in value:
            continue
        # In (2.5) two integrands were placed after nary with an empty m:e.
        # Move the existing following elements through dz into m:e, preserving
        # their exact order and every fraction/index. The third integral is valid.
        for nary in list(paragraph.xpath('.//m:nary')):
            expr = nary.find(qn('m:e'))
            if expr is None or _txt(expr).strip(' \t\n\r\u200b'):
                continue
            parent = nary.getparent()
            siblings = list(parent)[parent.index(nary)+1:]
            take = []
            for child in siblings:
                take.append(child)
                if 'dz' in _txt(child).replace(' ', '').replace('\u2009', ''):
                    break
            if not take or 'dz' not in _txt(take[-1]).replace(' ', '').replace('\u2009', ''):
                raise ValueError('Cannot locate the existing integrand ending dz in equation (2.5)')
            for child in list(expr):
                expr.remove(child)
            for child in take:
                parent.remove(child); expr.append(child)
            report['integrands_repaired'] += 1
    return report
