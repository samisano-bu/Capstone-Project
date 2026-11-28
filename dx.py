"""Small helpers for editing the submitted .docx in place with python-docx/lxml.
Paragraph XML mirrors the formatting already in the document (12-pt, double spaced)."""
import copy, re
from xml.sax.saxutils import escape
from docx import Document
from docx.shared import Inches
from docx.oxml import parse_xml
from docx.text.paragraph import Paragraph

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
SP2 = '<w:spacing w:after="0" w:before="0" w:line="480" w:lineRule="auto"/>'

def runs(text, base=""):
    """Markup: **bold**, *italic*, ^sup^, [[highlighted placeholder]]."""
    out, pos = [], 0
    for m in re.finditer(r"\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|\[\[[^\]]+\]\]", text):
        if m.start() > pos: out.append((text[pos:m.start()], ""))
        t = m.group(0)
        if t.startswith("**"): out.append((t[2:-2], "<w:b/><w:bCs/>"))
        elif t.startswith("[["): out.append(("[" + t[2:-2] + "]", '<w:highlight w:val="yellow"/>'))
        elif t.startswith("*"): out.append((t[1:-1], "<w:i/><w:iCs/>"))
        else: out.append((t[1:-1], '<w:vertAlign w:val="superscript"/>'))
        pos = m.end()
    if pos < len(text): out.append((text[pos:], ""))
    return "".join(f'<w:r><w:rPr>{base}{fmt}</w:rPr><w:t xml:space="preserve">{escape(s)}</w:t></w:r>' for s, fmt in out)

def P(text, indent=True, align="left", keep=False, base="", extra=""):
    ind = '<w:ind w:firstLine="720"/>' if indent else ""
    kn = '<w:keepNext/>' if keep else ""
    return parse_xml(f'<w:p {W}><w:pPr>{kn}{SP2}{ind}<w:jc w:val="{align}"/>{extra}</w:pPr>{runs(text, base)}</w:p>')

def H1(text, page_break=False):
    pb = '<w:pageBreakBefore/>' if page_break else ""
    return parse_xml(f'<w:p {W}><w:pPr><w:pStyle w:val="Heading1"/><w:keepNext/>{pb}{SP2}<w:jc w:val="center"/></w:pPr>{runs(text)}</w:p>')

def H2(text):
    return parse_xml(f'<w:p {W}><w:pPr><w:pStyle w:val="Heading2"/><w:keepNext/>{SP2}</w:pPr>{runs(text)}</w:p>')

def NUM(text, num_id):
    return parse_xml(f'<w:p {W}><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num_id}"/></w:numPr>{SP2}<w:ind w:left="720" w:hanging="360"/></w:pPr>{runs(text)}</w:p>')

def REF(text):
    return parse_xml(f'<w:p {W}><w:pPr>{SP2}<w:ind w:left="720" w:hanging="720"/></w:pPr>{runs(text)}</w:p>')

def label(kind, num):
    return P(f"**{kind} {num}**", indent=False, keep=True)

def title(text):
    return P(f"*{text}*", indent=False, keep=True)

def note(text):
    return P(f"*Note.* {text}", indent=False)

class Doc:
    def __init__(self, path):
        self.d = Document(path)
        self.body = self.d.element.body

    def paras(self):
        return [Paragraph(e, self.d) for e in self.body.iterchildren() if e.tag.endswith("}p")]

    def find(self, start):
        hits = [p for p in self.paras() if p.text.startswith(start)]
        assert len(hits) == 1, (start, len(hits))
        return hits[0]

    def set_text(self, start, text):
        """Replace a paragraph's runs, keeping its paragraph properties."""
        p = self.find(start)
        for r in list(p._p):
            if not r.tag.endswith("}pPr"): p._p.remove(r)
        for r in parse_xml(f'<w:p {W}>{runs(text)}</w:p>'): p._p.append(r)
        return p

    def replace_in(self, start, old, new):
        p = self.find(start)
        txt = p.text
        assert txt.count(old) == 1, (start, old)
        # rebuild keeping bold lead-ins of numbered recommendations
        b = [r for r in p.runs if r.bold]
        lead = b[0].text if b and txt.startswith(b[0].text) else None
        new_txt = txt.replace(old, new)
        if lead: new_txt = "**" + lead.strip() + "**" + (" " if lead.endswith(" ") else "") + new_txt[len(lead):]
        return self.set_text(start, new_txt)

    def insert_after(self, anchor, elements):
        a = anchor._p if isinstance(anchor, Paragraph) else anchor
        for e in elements:
            a.addnext(e); a = e
        return a

    def image(self, path, width_in=6.5, keep=True, alt=""):
        p = self.d.add_paragraph()
        p.add_run().add_picture(path, width=Inches(width_in))
        e = p._p
        for dp in e.iter("{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"):
            dp.set("descr", alt or path.rsplit("/", 1)[-1])
        e.getparent().remove(e)
        kn = '<w:keepNext/>' if keep else ""
        e.insert(0, parse_xml(f'<w:pPr {W}>{kn}<w:spacing w:after="60" w:before="0" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'))
        return e

    def figure(self, num, ttl, path, nt, width_in=6.5):
        return [label("Figure", num), title(ttl), self.image(path, width_in, keep=bool(nt), alt=ttl)] + ([note(nt)] if nt else [])

    def remove(self, start):
        p = self.find(start); p._p.getparent().remove(p._p)

def move_block(doc, first_start, n, after_start):
    """Move n consecutive body elements starting at the paragraph beginning with first_start
    to just after the paragraph beginning with after_start."""
    first = doc.find(first_start)._p
    els = [first]
    while len(els) < n: els.append(els[-1].getnext())
    anchor = doc.find(after_start)._p
    for e in els: e.getparent().remove(e)
    for e in els: anchor.addnext(e); anchor = e
