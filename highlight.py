"""Highlight everything in the Technical Report that differs from the submitted Milestone Three file.

A paragraph whose text matches a Milestone Three paragraph exactly is left alone. For a changed
paragraph, the closest Milestone Three paragraph is found; if most sentences are unchanged, only the new
or rewritten sentences are highlighted, otherwise the whole paragraph is. Run formatting is preserved
by splitting runs at highlight boundaries."""
import copy, difflib, re
from docx import Document

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
ABBR = r"(?<!et al)(?<!vs)(?<!e\.g)(?<!i\.e)(?<!Vol)(?<!No)(?<!pp)"
SPLIT = re.compile(ABBR + r"(?<=[.!?])\s+(?=[A-Z(“\"])")

def norm(s):
    """Whitespace-normalized text with figure numbers masked, so renumbering alone is not flagged as a change."""
    s = re.sub(r"(Figures? )\d+", r"\1#", s)
    return re.sub(r"\s+", " ", s).strip()

def sentences(text):
    out, pos = [], 0
    for m in SPLIT.finditer(text):
        out.append((pos, m.start())); pos = m.end()
    out.append((pos, len(text)))
    return [(a, b) for a, b in out if text[a:b].strip()]

def para_text(p):
    return "".join(t.text or "" for t in p.iter(W + "t"))

def old_texts(path):
    d = Document(path); out = []
    for p in d.element.body.iter(W + "p"):
        t = norm(para_text(p))
        if t: out.append(t)
    return out

def _set_hl(r, color):
    rpr = r.find(W + "rPr")
    if rpr is None:
        rpr = r.makeelement(W + "rPr", {}); r.insert(0, rpr)
    for h in rpr.findall(W + "highlight"): rpr.remove(h)
    h = rpr.makeelement(W + "highlight", {W + "val": color})
    # schema order: highlight comes after most run properties but before vertAlign etc.; append then move before vertAlign
    va = rpr.find(W + "vertAlign")
    if va is not None: va.addprevious(h)
    else: rpr.append(h)

def highlight_ranges(p, ranges, color="yellow"):
    """Highlight character ranges of paragraph p (ranges in the concatenated run text)."""
    if not ranges: return
    runs = [r for r in p.iter(W + "r") if r.find(W + "t") is not None]
    pos = 0
    for r in runs:
        ts = r.findall(W + "t")
        if len(ts) != 1:
            pos += sum(len(t.text or "") for t in ts); continue
        txt = ts[0].text or ""; a, b = pos, pos + len(txt); pos = b
        cuts = sorted({a, b} | {x for rg in ranges for x in rg if a < x < b})
        pieces = []
        for s, e in zip(cuts, cuts[1:]):
            hl = any(rs <= s and e <= re_ for rs, re_ in ranges)
            pieces.append((txt[s - a:e - a], hl))
        if len(pieces) == 1:
            if pieces[0][1]: _set_hl(r, color)
            continue
        prev = r
        for seg, hl in pieces:
            nr = copy.deepcopy(r); nr.find(W + "t").text = seg
            nr.find(W + "t").set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if hl: _set_hl(nr, color)
            prev.addnext(nr); prev = nr
        r.getparent().remove(r)

def mark_changes(doc_elements, old, color="yellow", whole_threshold=0.6):
    """doc_elements: iterable of paragraph elements to check. Returns counts."""
    old_set = set(old); n_whole = n_part = 0
    for p in doc_elements:
        t = para_text(p); nt = norm(t)
        if not nt or nt in old_set: continue
        best = difflib.get_close_matches(nt, old, n=1, cutoff=0.6)
        sents = sentences(t)
        if best:
            old_sents = {norm(best[0][a:b]) for a, b in sentences(best[0])}
            new_ranges = [(a, b) for a, b in sents if norm(t[a:b]) not in old_sents]
            if not new_ranges:
                continue                        # only deletions: nothing new to highlight
            is_heading = p.find(W + "pPr") is not None and p.find(W + "pPr").find(W + "pStyle") is not None
            if new_ranges and not is_heading and len(new_ranges) / max(len(sents), 1) <= whole_threshold:
                highlight_ranges(p, new_ranges, color); n_part += 1; continue
        highlight_ranges(p, [(0, len(t))], color); n_whole += 1
    return n_whole, n_part
