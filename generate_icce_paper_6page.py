"""
generate_icce_paper_6page.py -- BrainFusionLite formatted for IEEE ICCE 2026
submission, enforced to a strict 6-page maximum per reviewer instruction
("Reduce the paper to a maximum of 6 pages using the IEEE conference
template. Do not submit a long medical-imaging manuscript.") This is a
separate, more aggressively condensed derivative of generate_icce_paper.py
(which renders BrainFusionLite_ICCE2026.docx, ~10 pages) -- same real
numbers throughout, no new experiments, but every section rewritten for
brevity and every reviewer-response caveat stated once, prominently,
rather than repeated at each mention across sections.

Follows the reviewer's suggested 6-page layout:
  Page 1: Title, abstract, introduction, ICCE/edge-healthcare motivation.
  Page 2: Proposed deployment framework and BrainFusionLiteV2 architecture.
  Page 3: Training protocol, result hierarchy table, core performance.
  Page 4: Site confound, external validation, clinical-safety workflow.
  Page 5: Computational efficiency, explainability, literature comparison.
  Page 6: Discussion, limitations, conclusion, and references.

Formatted to match the official IEEE conference-template-letter.pdf
structural conventions: title without a colon-subtitle (Xplore does not
index subtitles), up to 6 authors in a multi-column grid, run-in
bold-italic Abstract/Keywords, "TABLE I. CAPTION" above tables, "Fig. 1.
Caption." below figures, unnumbered ACKNOWLEDGMENT/REFERENCES headings,
copyright-line placeholder. The funding-footnote text box is omitted per
the template's own instruction ("If none, delete this text box") -- add
it back if a real funding source applies.
"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pathlib import Path

FIG = Path("./brats2020/paper_figures")
doc = Document()

# ---------------------------------------------------------------------------
# Page / section setup
# ---------------------------------------------------------------------------
sec0 = doc.sections[0]
sec0.page_width = Inches(8.5)
sec0.page_height = Inches(11)
sec0.left_margin = sec0.right_margin = Inches(0.625)
sec0.top_margin = Inches(0.75)
sec0.bottom_margin = Inches(1.0)


def set_columns(section, num=2, space_in=0.25):
    sectPr = section._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols')
        sectPr.append(cols)
    cols.set(qn('w:num'), str(num))
    cols.set(qn('w:space'), str(int(space_in * 1440)))
    cols.set(qn('w:equalWidth'), "1")


style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(10)
rpr = style.element.get_or_add_rPr()
rFonts = rpr.find(qn('w:rFonts'))
if rFonts is None:
    rFonts = OxmlElement('w:rFonts')
    rpr.append(rFonts)
rFonts.set(qn('w:eastAsia'), 'Times New Roman')
style.paragraph_format.space_before = Pt(0)
style.paragraph_format.space_after = Pt(3)
style.paragraph_format.line_spacing = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sf(run, size=10, bold=False, italic=False, small_caps=False, color=None, name='Times New Roman', highlight=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.small_caps = small_caps
    if color:
        run.font.color.rgb = RGBColor(*color)
    if highlight:
        # True -> yellow (accumulated changes from earlier reviewer rounds);
        # a specific WD_COLOR_INDEX value (e.g. RED) marks a single, later
        # round distinctly so it isn't lost among earlier yellow highlights.
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW if highlight is True else highlight


def title_block(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(text)
    sf(r, size=24)


def author_grid(authors):
    """authors: list of dicts with name/dept/org/city/email. Lays out up to
    3 per row (official template pattern), each block centered in its own
    table cell so multi-column author blocks align like the real template."""
    n = len(authors)
    per_row = 3 if n > 2 else n
    rows_needed = (n + per_row - 1) // per_row
    idx = 0
    for _ in range(rows_needed):
        row_authors = authors[idx: idx + per_row]
        idx += per_row
        t = doc.add_table(rows=1, cols=len(row_authors))
        t.autofit = True
        for i, a in enumerate(row_authors):
            cell = t.rows[0].cells[i]
            lines = [a["name"], a["dept"], a["org"], a["city"], a["email"]]
            for li, line in enumerate(lines):
                p = cell.paragraphs[0] if li == 0 else cell.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(line)
                sf(r, size=10, italic=(li > 0))
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(4)


def h1(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    sf(r, size=10, bold=True, small_caps=True)


def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    sf(r, size=10, bold=False, italic=True)


def body(text, indent=True, size=9.5, sb=0, sa=3, align=WD_ALIGN_PARAGRAPH.JUSTIFY, highlight=False):
    """text: a string, or a list of (segment_text, highlight_bool) tuples
    so specific sentences within one paragraph can be marked as changed."""
    p = doc.add_paragraph()
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.15)
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after = Pt(sa)
    if isinstance(text, str):
        text = [(text, highlight)]
    for segment, hl in text:
        r = p.add_run(segment)
        sf(r, size=size, highlight=hl)
    return p


def abstract_kw(label, text, size=9):
    """text: a string, or a list of (segment_text, highlight_bool) tuples
    so specific sentences can be marked as changed without highlighting
    the whole paragraph."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(5)
    r1 = p.add_run(label + "—")
    sf(r1, size=size, bold=True, italic=True)
    if isinstance(text, str):
        text = [(text, False)]
    for segment, hl in text:
        r2 = p.add_run(segment)
        sf(r2, size=size, highlight=hl)


def cap_table(text, size=8, highlight=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True  # caption must not separate from its table
    r = p.add_run(text.upper())
    sf(r, size=size, small_caps=True, highlight=highlight)


def cap_fig(text, size=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    sf(r, size=size)


def fig(path, width_in=3.1, caption_text=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True  # figure must not separate from its caption
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    if caption_text:
        cap_fig(caption_text)


def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


TABLE_MAX_WIDTH_IN = 3.45  # measured column width is 3.5in (252pt); this leaves a
                           # small safety margin -- t.autofit=True alone measured
                           # 262.8pt (wider than the column), a real overflow this fixes.


def _fix_table_width(t, headers, total_width_in=TABLE_MAX_WIDTH_IN, min_col_in=0.42):
    """Force a fixed table layout sized to fit inside the two-column section's
    actual column width, distributing width by header length (so long headers
    like "Paired t p" aren't crushed) with a minimum per-column floor."""
    lengths = [max(len(h), 3) for h in headers]
    total_len = sum(lengths)
    raw = [total_width_in * l / total_len for l in lengths]
    widths = [max(w, min_col_in) for w in raw]
    scale = total_width_in / sum(widths)
    widths = [w * scale for w in widths]

    t.autofit = False
    layout = OxmlElement('w:tblLayout')
    layout.set(qn('w:type'), 'fixed')
    t._tbl.tblPr.append(layout)
    tblGrid = t._tbl.find(qn('w:tblGrid'))
    if tblGrid is not None:
        for i, gc in enumerate(tblGrid.findall(qn('w:gridCol'))):
            gc.set(qn('w:w'), str(int(widths[i] * 1440)))
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Inches(widths[i])
    t.width = Inches(total_width_in)


def tbl(number_label, caption_text, headers, rows, font_size=7, highlight=False, row_colors=None, caption_highlight=None):
    """highlight=False shades every cell pale yellow instead of the default
    header blue, marking the whole table as newly added/changed in response
    to a specific reviewer round, the table-level equivalent of run-level
    text highlighting. row_colors: optional {row_index: hex_color} to shade
    only specific data rows (0-indexed into `rows`), for marking just the
    cells changed in one later round without re-marking the whole table.
    caption_highlight: optional WD_COLOR_INDEX to color just the "Table N."
    caption run (e.g. after a renumbering pass), independent of `highlight`,
    which still controls header/cell shading."""
    row_colors = row_colors or {}
    cap_table(f"Table {number_label}. {caption_text}",
              highlight=highlight if caption_highlight is None else caption_highlight)
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    hdr_color = "FFF2AE" if highlight else "D9E2F3"
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        sf(r, size=font_size, bold=True)
        shade_cell(hdr[i], hdr_color)
    for row_idx, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            txt = str(val)
            b = txt.startswith("**")
            txt = txt.replace("**", "")
            r = p.add_run(txt)
            sf(r, size=font_size, bold=b)
            if row_idx in row_colors:
                shade_cell(cells[i], row_colors[row_idx])
            elif highlight:
                shade_cell(cells[i], "FFFDE7")
    _fix_table_width(t, headers)
    t.rows[0].cells[0].paragraphs[0].paragraph_format.keep_with_next = True
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(3)
    return t


def refs_block(ref_list):
    for i, r in enumerate(ref_list, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.12)
        p.paragraph_format.first_line_indent = Inches(-0.12)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 0.85
        run = p.add_run(f"[{i}] {r}")
        sf(run, size=6.2)


def unnumbered_heading(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    sf(r, size=10, bold=True, small_caps=True)


def blt(text, size=9.5, highlight=False):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Inches(0.25)
    r = p.add_run(text)
    sf(r, size=size, highlight=highlight)


# ===========================================================================
# TITLE / AUTHOR BLOCK (single column) -- title has no colon-subtitle per
# the official template's Xplore indexing note.
# ===========================================================================
title_block(
    "BrainFusionLiteV2: A Deployment-Oriented Framework for "
    "Trustworthy Multimodal Glioma Grading"
)
author_grid([
    {"name": "1st Author Name", "dept": "dept. name of organization", "org": "name of organization", "city": "City, Country", "email": "email address or ORCID"},
    {"name": "2nd Author Name", "dept": "dept. name of organization", "org": "name of organization", "city": "City, Country", "email": "email address or ORCID"},
    {"name": "3rd Author Name", "dept": "dept. name of organization", "org": "name of organization", "city": "City, Country", "email": "email address or ORCID"},
])
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
p.paragraph_format.space_before = Pt(10)
r = p.add_run("978-IX-XXXX-XXXX-IX/26/$XX.00 ©2026 IEEE")
sf(r, size=8)
doc.add_paragraph()

# ===========================================================================
# BODY (two columns from here on)
# ===========================================================================
body_sec = doc.add_section(WD_SECTION.CONTINUOUS)
body_sec.left_margin = body_sec.right_margin = Inches(0.625)
body_sec.top_margin = Inches(0.75)
body_sec.bottom_margin = Inches(1.0)
set_columns(body_sec, 2)

abstract_kw(
    "Abstract",
    [
        (
            " Trustworthy medical AI for consumer-grade and edge healthcare "
            "systems needs more than high benchmark accuracy; it needs "
            "leakage-free inputs, realistic preprocessing, calibrated "
            "outputs, and measured resource efficiency. BrainFusionLiteV2 is "
            "a lightweight (5.27M-parameter) deployment-oriented framework "
            "for multimodal glioma grading, built for clinician-supervised "
            "triage on commodity hardware.",
            True
        ),
        (
            " Its cross-attention fusion is inspectable, not a claimed "
            "advance over simpler alternatives. ",
            WD_COLOR_INDEX.RED
        ),
        (
            "Its primary result is pooled AUC=0.898 (single-model, "
            "deployable); an exploratory multi-slice variant reaches 0.933 "
            "but is not significantly better. Two audits matter more than "
            "either number. ",
            True
        ),
        (
            "First, the full four-channel model remains internally "
            "validated only. A matched two-channel control drops from "
            "0.906 internally to 0.784 on an independent hospital cohort "
            "(UCSF-PDGM); low-grade sensitivity collapses to 7%. This "
            "external validation reveals a deployment gap internal "
            "cross-validation hides. ",
            WD_COLOR_INDEX.RED
        ),
        (
            "Second, BraTS 2020 itself is site-confounded. A classifier "
            "given only a subject's site of origin reaches 97.0% "
            "accuracy, above the model's own 83.7% -- showing this widely "
            "used benchmark can reward shortcut learning. ",
            WD_COLOR_INDEX.RED
        ),
        (
            "We therefore position BrainFusionLiteV2 as decision support "
            "requiring mandatory clinician review, not autonomous "
            "diagnosis.",
            True
        ),
        (
            " We offer this evaluation framework -- leakage control, "
            "external validation, and site-confound auditing -- as the "
            "paper's main contribution.",
            WD_COLOR_INDEX.RED
        ),
    ]
)
abstract_kw(
    "Keywords",
    [(
        " glioma grading, trustworthy healthcare AI, edge AI, multimodal "
        "fusion, clinical decision support, deployment-oriented evaluation.",
        True
    )]
)

# ===========================================================================
# I. INTRODUCTION
# ===========================================================================
h1("I. Introduction")
body(
    [(
        "The WHO high-grade/low-grade (HGG/LGG) distinction directly "
        "determines treatment intensity, so a fast, reliable grading tool "
        "matters clinically [1], [2]. But published multimodal glioma-grading "
        "studies often report inflated accuracy: benchmark protocols quietly "
        "rely on post-treatment metadata, degenerate attention modules, or "
        "oracle-guided slice selection that would not be available at "
        "deployment. This paper proposes a deployment-oriented evaluation "
        "framework that closes that gap.",
        True
    ), (
        " BrainFusionLiteV2 implements it: a lightweight (5.27M-parameter) "
        "multimodal architecture practical on commodity hardware for "
        "portable, edge, and telemedicine use (Sec. IV-E). It is an "
        "inspectable implementation of the framework (Sec. V-C), not a "
        "claimed advance over simpler fusion (Sec. IV-A).",
        WD_COLOR_INDEX.RED
    )],
    sb=1
)
body(
    [(
        "The framework enforces five deployment-realistic conditions: "
        "leakage-free metadata, an inspectable fusion mechanism, "
        "segmentation-free slice selection, multi-seed statistical "
        "validation, and quantified site-confound bounds -- the last of "
        "these is easy to miss and structural, not incidental.",
        True
    ), (
        " A classifier given only a subject's site of origin reaches "
        "97.0% accuracy on this cohort, exceeding the model's own 83.7%. "
        "This is a property of BraTS 2020 itself, not only a limitation "
        "of this model (Sec. IV).",
        WD_COLOR_INDEX.RED
    ), (
        " Beyond a leave-site-out retraining, Sec. IV-C2 reports a "
        "genuinely external validation on an independent hospital's "
        "cohort (UCSF-PDGM). A matched two-channel control drops from "
        "0.906 internally to 0.784 externally; low-grade sensitivity "
        "collapses to 7%. This is this paper's most clinically important "
        "finding.",
        WD_COLOR_INDEX.RED
    )]
)
body("This paper's contributions are:", indent=False, sa=1)
blt(
    "A deployment-oriented evaluation framework for trustworthy "
    "multimodal glioma grading, integrating leakage-free metadata, "
    "verifiable fusion, segmentation-free slicing, and multi-seed "
    "statistics.",
    highlight=True,
)
blt(
    "A lightweight BrainFusionLiteV2 implementation suitable for "
    "commodity CPU, portable diagnostic systems, telemedicine "
    "workstations, and edge healthcare settings (Sec. IV-E) -- a "
    "case-study realization of the framework, not a claimed "
    "architectural advance.",
    highlight=True,
)
blt(
    "A benchmark audit showing that a widely used benchmark can reward "
    "shortcut learning -- via leakage, oracle preprocessing, site "
    "confounding, calibration, and external-validation gaps -- materially "
    "changing the interpretation of performance.",
    highlight=True,
)
blt(
    "A clinical-safety workflow that keeps the model as "
    "triage/second-reader support, requiring mandatory clinician "
    "review, rather than autonomous diagnosis.",
    highlight=True,
)
body(
    "None of these is specific to cross-attention fusion (Sec. V-C); "
    "each would apply to essentially any multimodal architecture "
    "evaluated on this benchmark under the same protocol.",
    indent=False, sa=1
)
body(
    "This work is positioned for consumer and edge healthcare systems "
    "rather than autonomous diagnosis. BrainFusionLiteV2 is designed "
    "for clinician-supervised triage on commodity hardware, where low "
    "model size, local inference, calibration, and explicit failure "
    "analysis are necessary before AI output can be trusted. The "
    "contribution is therefore not only a glioma-grading model, but a "
    "deployment-oriented evaluation framework for trustworthy "
    "healthcare AI in consumer-grade and edge-computing environments.",
    indent=False, sa=1, highlight=True
)

h1("II. Related Work")
body(
    "CNN and Transformer approaches to glioma classification report "
    "95-99% accuracy under varied protocols [3], [4]; capsule networks "
    "[5] and GAN-based augmentation [6] have also been explored. Vision "
    "Transformers [7] often destabilize on BraTS-sized cohorts without "
    "large-scale pretraining. EfficientNet [8] offers a strong "
    "accuracy-per-parameter trade-off and is our image branch. "
    "Multimodal fusion of imaging with clinical/genomic data improves "
    "prognosis in several studies [9]-[11], and cross-attention has been "
    "used for pathology and segmentation fusion [12], [13] following "
    "the Transformer formulation [14] -- but we are not aware of prior "
    "work that verifies its attention module's softmax behavior under "
    "the token counts actually used. Grad-CAM [15] is the standard "
    "explainability tool but is usually reported qualitatively; a 2023 "
    "meta-analysis of DL glioma-grading studies found pooled AUC=0.98 "
    "[16], well above the leakage-free result reported here, consistent "
    "with its own finding that included studies often lack a common "
    "validation protocol.",
    sb=1
)

# ===========================================================================
# III. METHODOLOGY
# ===========================================================================
h1("III. Proposed Deployment Framework")
body(
    "Each subsection below operationalizes one of Sec. I's five "
    "conditions directly, through the BrainFusionLiteV2 architecture "
    "that serves as the framework's lightweight implementation.",
    indent=False, sa=1
)
h2("A. Dataset and Leakage-Free Metadata")
body(
    "BraTS 2020: 369 subjects (293 HGG/76 LGG), 4 co-registered, "
    "skull-stripped MRI sequences (FLAIR, T1, T1ce, T2), 224x224 "
    "per-slice input [17], [18]. Survival duration and extent-of-"
    "resection are observed only post-treatment and are 36.0%/50.4% "
    "missing; we use only min-max-normalized age (Age_norm) as clinical "
    "metadata, the sole variable genuinely available pre-treatment. All "
    "11 TCGA tissue-source-sites within the TCIA-sourced subset (167 "
    "subjects) are grade-pure (Sec. IV) -- a structural fact about how "
    "the source collections were assembled, exploited below rather than "
    "left implicit.",
    sb=1
)
h2("B. Segmentation-Free Slice Selection")
body(
    "Each subject is represented by s* = argmax_k sum_m ||I_m(:,:,k)>"
    "tau||_1 (tau=0.01), the slice with the largest brain-tissue "
    "footprint across the four modalities -- computed from raw "
    "intensity alone, requiring no annotation step unavailable at "
    "deployment."
)
body(
    "We present this heuristic explicitly as a practical compromise, "
    "not a claim of tumor localization: the largest-footprint slice "
    "does not guarantee the most tumor-informative slice, and can "
    "plausibly fail for small, peripheral, multifocal, infiltrative, "
    "or otherwise subtle lesions. The trained multi-slice extension "
    "(Sec. IV-A2) partly mitigates this but remains a small, fixed "
    "neighborhood, not true volumetric modeling, since gliomas are "
    "heterogeneous 3D lesions whose enhancement, necrosis, edema, or "
    "infiltrative margins may lie outside any fixed slice window; "
    "learned segmentation-free localization, multi-instance slice "
    "aggregation, and full 3D modeling (Sec. V-C) are the concrete "
    "next steps this motivates, not a solved problem.",
    highlight=False
)
h2("C. Spatial Cross-Attention Fusion")
body(
    "EfficientNet-B0 (4-channel-adapted) yields a pooled feature "
    "v_img in R^256 and 49 spatial tokens T_img in R^{49x256}. Age is "
    "encoded by a 3-layer BatchNorm MLP into f_meta in R^256. Metadata "
    "queries the image tokens (Q=f_meta, K=V=T_img); with 4 heads, "
    "d_k=64:"
)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("head_i = softmax(QWi^Q(KWi^K)^T/√64)·VWi^V, i=1..4   (1)")
sf(r, size=9, italic=True)
body(
    "giving a genuine 49-way softmax per head, verified by inspection "
    "(weights sum to 1.0 across 49 non-uniform values) -- unlike an "
    "earlier single-token design (Q=K=V, one token each) whose softmax "
    "is identically 1 for any input, computing a fixed transform, not "
    "attention. Heads concatenate to A in R^256, combine with f_meta by "
    "residual+LayerNorm and a feed-forward sublayer, then fuse with "
    "v_img (residual+LayerNorm) before a 2-layer classifier. "
    "MultiSliceBrainFusionLiteV2 applies this identical module to a "
    "3-slice window instead of one slice: the encoder runs once per "
    "slice, the three v_img are averaged, and the three 49-token grids "
    "are concatenated into one 147-token sequence, so K/V span three "
    "slices' worth of real spatial tokens -- the only change relative "
    "to the single-slice model (Sec. IV-A2). A third configuration, "
    "restricted to 2 input channels (FLAIR+T1ce) instead of 4, exists "
    "purely to enable a fair external-validation comparison against a "
    "cohort that does not distribute native T1/T2 (Sec. IV-C2); it is "
    "otherwise architecturally identical.",
    sa=1
)
body(
    "5,266,846 parameters total: EfficientNet-B0 backbone 76.1%, "
    "spatial token/pool projection 12.5%, cross-attention (4 heads) + "
    "FFN 10.0%, metadata MLP 0.8%, classifier head 0.6%.",
    sa=1
)
h2("D. Training Protocol")
body(
    "AdamW [19] (lr=3e-4, wd=1e-4), CosineAnnealingLR, batch size 8, 10 "
    "epochs, patient-level StratifiedKFold (k=5, seed 42; seed 123 for "
    "replication). Class imbalance (293:76) is handled by "
    "WeightedRandomSampler plus class-weighted cross-entropy. All "
    "compared models use identical epoch budgets -- an earlier "
    "30-vs-10-epoch mismatch is corrected throughout. Significance is "
    "tested via paired t-test corroborated by Wilcoxon signed-rank; at "
    "n=5 folds Wilcoxon's minimum p-value is 0.0625, stated explicitly "
    "rather than left to imply more confidence than n=5 supports."
)

# ===========================================================================
# IV. RESULTS
# ===========================================================================
h1("IV. Results")
body(
    [
        ("To keep the result hierarchy clear and short, ", True),
        ("Table I", WD_COLOR_INDEX.BLUE),
        (
            " separates the primary result from every ensemble, "
            "exploratory, stress-test, and external-validation number "
            "before any is individually introduced. 0.8978 is the "
            "headline result; 0.9331 is mentioned only as an exploratory "
            "best point estimate, since the multi-slice gain is not "
            "significant.",
            True
        ),
    ],
    indent=False, sa=1
)
tbl("I", "Result hierarchy at a glance -- primary, secondary, stress-test, and exploratory results",
    ["Tier", "Role", "Value to report"],
    [
        ["**Primary result**", "**Single-model, seg.-free, deployable BrainFusionLiteV2**", "**AUC=0.8978±0.0454**"],
        ["Secondary ensemble", "Untuned / tuned 5-seed ensemble", "AUC=0.9202 / 0.9292"],
        ["Exploratory result", "Multi-slice ensemble; best point estimate only", "AUC=0.9331"],
        ["Stress test", "Site-stratified / leave-site-out", "AUC=0.8466 / 0.8527"],
        ["External check", "Matched two-channel FLAIR+T1ce control", "AUC=0.7843"],
    ],
    highlight=True, caption_highlight=WD_COLOR_INDEX.BLUE)
h2("A. Core Comparison and Cost of Removing the Segmentation Oracle")
tbl("II", "Core fusion-mechanism comparison, matched 2-seed pooled (seeds 42+123, n=10)",
    ["Model", "Oracle slices", "Seg.-free (matched 2-seed)"],
    [
        ["Age-only MLP", "0.5734±0.073", "0.5734±0.073 (no image, slice-invariant)"],
        ["Image-only (EffNet-B0)", "0.9412", "0.8692 (Δ−0.072, p<.0001)"],
        ["Concat Fusion", "0.9385±0.035", "0.9071±0.036 (2-seed pooled)"],
        ["FiLM Fusion [20]", "0.9328±0.034", "0.9167±0.034 (2-seed pooled)"],
        ["**BrainFusionLiteV2**", "**0.9271±0.044**", "**0.8926±0.054 (2-seed matched)**"],
    ],
    highlight=False, caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    [
        (
            "This table is deliberately restricted to the shared 2-seed "
            "match (seeds 42+123) so every model, including "
            "BrainFusionLiteV2, is compared on identical folds. ",
            WD_COLOR_INDEX.RED
        ),
        ("Table III", WD_COLOR_INDEX.BLUE),
        (
            " below reports BrainFusionLiteV2's separate, final result: "
            "the five-seed pooled deployable AUC (0.8978±0.0454) this "
            "paper is anchored to.",
            WD_COLOR_INDEX.RED
        ),
    ],
    indent=False, size=7.5, sb=0, sa=3
)
body(
    "Removing the oracle costs image-only 7.2 AUC points; BrainFusionLiteV2 "
    "drops a comparable ~4-5 points (single-seed 0.9271 "
    "oracle vs. 0.8864 seg.-free, seed 42). Pooled "
    "across 2 seeds, BrainFusionLiteV2's comparison "
    "against Concat does not favor cross-attention: it is "
    "1.15 points BEHIND Concat (p=0.08) and 0.57 behind FiLM "
    "(p=0.51) -- neither significant, but the point estimate favors "
    "concatenation, consistent with our position that "
    "cross-attention offers no established advantage.",
    sa=1, highlight=False
)
body(
    [
        (
            "To report age-only, image-only, both fusion baselines, and "
            "BrainFusionLiteV2 in one main table under the deployable "
            "seg.-free protocol rather than only oracle slices, we "
            "trained Concat and FiLM on seg.-free slices (seeds 42, 123, "
            "matching ",
            True
        ),
        ("Table II's", WD_COLOR_INDEX.BLUE),
        (
            " oracle-slice seed pair exactly), rather than leaving the "
            "seg.-free comparison asserted without direct evidence. "
            "Under this real protocol both simpler mechanisms show a "
            "numerically larger, still non-significant, edge over "
            "BrainFusionLiteV2 (",
            True
        ),
        ("Table II's", WD_COLOR_INDEX.BLUE),
        (
            " matched 2-seed value, 0.8926±0.054) than under oracle "
            "slices: Concat by 1.45 points (p=0.222, Wilcoxon p=0.375) "
            "and FiLM by 2.41 points (p=0.078, Wilcoxon p=0.131), "
            "matched exactly by seed and fold -- extending, not "
            "reversing, Sec. V-C's null fusion-mechanism finding under "
            "the protocol this paper actually deploys.",
            True
        ),
    ],
    sa=1
)
body(
    [
        (
            "The single-seed deployable result (seed 42) shows a "
            "0.814-0.962 per-fold spread wider than any fusion-mechanism "
            "difference in this paper, so we repeat the full pipeline "
            "across 5 independent seeds (25 folds total).", True
        ),
        (" ", True),
        ("Table III", WD_COLOR_INDEX.BLUE),
        (
            " reports this separately from the matched 2-seed "
            "comparison above: BrainFusionLiteV2's final, five-seed "
            "pooled deployable result.",
            WD_COLOR_INDEX.RED
        ),
    ],
    sb=1, sa=1
)
tbl("III", "Deployable seg.-free pipeline, repeated across 5 independent seeds",
    ["Seed", "Mean AUC"],
    [
        ["42", "0.893"],
        ["123", "0.892"],
        ["2024", "0.900"],
        ["3407", "0.904"],
        ["9999", "0.900"],
        ["**Pooled (25 folds)**", "**0.8978±0.0454**"],
    ], caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    "Between-seed spread is 0.0120 AUC (1.3% of the pooled mean) "
    "despite each seed reassigning every patient to a different fold "
    "and reinitializing every model from scratch, confirming the "
    "deployable result generalizes across independent patient-to-fold "
    "assignments. GPU "
    "nondeterminism separately means even a fixed seed is not "
    "perfectly reproducible on this hardware, which is why the pooled "
    "figure, not any single seed, is the result that should be cited.",
    sb=1, sa=1
)
h2("A2. Seed Ensembling, Hyperparameter Tuning, and a Multi-Slice Check")
body(
    [
        (
            "Two further, leakage-free attempts to improve on the "
            "single-model 0.8978 (",
            False
        ),
        ("Table I", WD_COLOR_INDEX.BLUE),
        (
            "): averaging the 5 seeds' out-of-fold predictions "
            "-- valid since each seed's StratifiedKFold holds every subject out "
            "exactly once -- raises pooled AUC to 0.9202 (LGG sens. 0.816); "
            "tuning (lr, epochs) on a dedicated inner split, then ensembling "
            "the 5 tuned models, reaches 0.9292 but trades LGG sensitivity down "
            "to 0.724. Neither ensemble supersedes the single-model 0.8978 that "
            "the rest of this paper is anchored to. As a brief check that the "
            "framework generalizes beyond the fusion-mechanism question above "
            "-- not an independent architectural contribution -- "
            "MultiSliceBrainFusionLiteV2 (Sec. III-C), trained end-to-end across "
            "the same 5-seed protocol, reaches 0.9083 single-model and 0.9331 "
            "ensembled, the only configuration improving LGG sensitivity (0.842) "
            "alongside accuracy. Neither the single-model gain (paired t "
            "p=0.076) nor the ensemble's lead over either single-slice ensemble "
            "(paired bootstrap p=0.167, p=0.747) reaches significance: we treat "
            "0.9331 as this paper's best point estimate, not a proven "
            "improvement, and every mechanism analysis elsewhere remains "
            "anchored to 0.8978.",
            False
        ),
    ],
    sa=1
)
h2("B. Site-Stratified Stress Test: A Structural Confound, Not Only a Limitation")
tbl("IV", "Site-stratified performance, pooled out-of-fold predictions",
    ["Site", "n (HGG/LGG)", "AUC", "Acc."],
    [
        ["2013", "30 (20/10)", "0.670", "0.767"],
        ["CBICA", "88 (88/0)", "undef.", "0.955"],
        ["TCIA", "167 (102/65)", "0.810", "0.755"],
        ["BraTS2020-new", "84 (83/1)", "0.24 (n=1 LGG)", "0.905"],
        ["**Overall (pooled)**", "**369 (293/76)**", "**0.847**", "**0.837**"],
    ], caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    "All 11 TCGA tissue-source-sites in the TCIA subset are grade-pure "
    "(7 HGG, 4 LGG, zero mixed), and 84 subjects present only in the "
    "2020 release are 98.8% HGG -- an even purer confound than CBICA. A "
    "trivial classifier predicting the majority grade of a subject's "
    "known site/vintage is correct for all 88 CBICA, all 167 TCIA, and "
    "83/84 BraTS2020-new subjects, plus 20/30 in the 2013 cohort -- "
    "358/369 = 97.0% accuracy using site identity alone, no image "
    "required, ABOVE the trained model's actual pooled accuracy of "
    "83.7% (chi2(3,n=369)=79.4, p=4.1e-17, Cramer's V=0.464). A "
    "Kruskal-Wallis test rules out age as a second site-shortcut "
    "channel (HGG-only p=0.30). We state this plainly, as a central "
    "trustworthiness audit rather than only a limitation confined "
    "to this paper's model: a widely used benchmark can reward "
    "shortcut learning, and this evaluation protocol exists to expose "
    "that risk. BraTS 2020, as publicly distributed, is "
    "structurally problematic for unconstrained HGG/LGG benchmarking "
    "unless site or source-collection effects are explicitly controlled "
    "for -- a property of how the dataset was assembled, applying "
    "mechanically to any classifier trained on it, including prior "
    "literature (Sec. IV-F), and to our knowledge not reported "
    "elsewhere.",
    sb=1, sa=1
)
h2("C. Leave-Site-Out Validation")
tbl("V", "Leave-site-out CV, BrainFusionLiteV2 (seg.-free); protocol identical to Table III",
    ["Held-out", "n (HGG/LGG)", "AUC", "Acc.", "LGG sens."],
    [
        ["2013", "30 (20/10)", "0.805", "0.833", "0.700"],
        ["BraTS2020-new", "84 (83/1)", "0.627", "0.940", "0.00 (n=1)"],
        ["CBICA", "88 (88/0)", "undef.", "0.989", "undef. (n=0)"],
        ["TCIA", "167 (102/65)", "0.704", "0.611", "0.862"],
        ["**Pooled**", "**369 (293/76)**", "**0.853**", "**0.794**", "**0.829**"],
    ],
    highlight=False, caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    [
        (
            "To establish a stricter leave-site/source-out validation "
            "than random-split re-stratification alone can provide, we "
            "retrain the deployable model four times, each time holding "
            "one entire site out of training, sampler, and loss "
            "computation -- unlike ",
            True
        ),
        ("Table IV", WD_COLOR_INDEX.BLUE),
        (
            ", which only re-stratifies an already-trained, "
            "randomly-split model's predictions by site. Pooled AUC "
            "(0.853) and LGG sensitivity (82.9%) are close to the "
            "random-split figures (0.847, 75.0%), though TCIA alone "
            "still shows reduced HGG sensitivity (45.1%). We discuss "
            "this held-out-site unevenness explicitly rather than let "
            "the pooled figure alone speak for site-invariance: two of "
            "the four held-out groups are one-class or near-one-class "
            "by construction (CBICA: 0 LGG, AUC undefined; "
            "BraTS2020-new: 1 LGG, statistically uninterpretable) and "
            "cannot themselves demonstrate site-invariant discrimination. "
            "Only 2013 and TCIA have genuine LGG diversity, and TCIA -- "
            "the largest held-out group -- is the weaker result. Because "
            "AUC is undefined or unstable for half of the four groups, "
            "this experiment shows partial robustness at the "
            "interpretable sites, not uniform site-invariance, and is "
            "not a substitute for genuine external validation: Sec. "
            "IV-C2 reports exactly that separately, on a cohort where "
            "every subject provides an interpretable measurement.",
            True
        ),
    ],
    sb=1, sa=1
)
h2("C2. Genuine External Validation (UCSF-PDGM)")
body(
    [(
        "We present this section as a strength of the proposed "
        "framework, not a weakness of the model. External validation "
        "reveals the deployment gap internal cross-validation hides. "
        "The full four-channel deployable model (0.8978, ",
        True
    ), (
        "Table III",
        WD_COLOR_INDEX.BLUE
    ), (
        ") remains internally validated only and has never been "
        "evaluated externally.",
        True
    ), (
        " The Kaggle mirror of our external cohort, UCSF-PDGM [25] "
        "(n=495, no subject overlap, verified by ID), distributes only "
        "FLAIR+T1ce+segmentation. Rather than zero-pad missing channels "
        "for an unfair test, we trained a matched two-channel control on "
        "BraTS 2020 (5 seeds x 5 folds, Sec. III-C); its internal pooled "
        "AUC (0.9058±0.0294) matches the full 4-channel model. It is "
        "this control, not the primary model, that is evaluated "
        "externally below with zero retraining.",
        WD_COLOR_INDEX.RED
    )],
    indent=False, sa=1
)
tbl("VI", "Genuine external validation: BraTS-trained FLAIR+T1ce control on UCSF-PDGM (n=495)",
    ["", "Internal (BraTS)", "External (UCSF-PDGM)"],
    [
        ["Pooled/grand AUC", "0.9058±0.0294", "**0.7843** [0.726, 0.838]"],
        ["HGG sensitivity", "0.840±0.107", "0.961"],
        ["LGG sensitivity", "0.772±0.174", "**0.071**"],
        ["ECE (uncalibrated)", "0.113", "**0.045**"],
    ],
    highlight=False,
    row_colors={1: "C6EFCE", 2: "C6EFCE", 3: "C6EFCE"},
    caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    [(
        "HGG/LGG sensitivity and ECE are separate rows for both columns, "
        "not one combined figure. Internal values are genuine out-of-fold "
        "statistics reconstructed from this control's saved checkpoints "
        "(sensitivity: mean±std across 25 folds; ECE: pooled across those "
        "same folds, uncalibrated), so internal and external are directly "
        "comparable. The favorable external ECE (0.045 vs. 0.113 "
        "internally) does not show calibration transfer -- see Sec. IV-D.",
        WD_COLOR_INDEX.BRIGHT_GREEN
    )],
    indent=False, size=7.5, sb=0, sa=3
)
body(
    [
        (
            "A paired bootstrap (10,000 resamples, 95% CI [0.726, 0.838]) "
            "confirms a real ~12-point drop from the internal estimate, not "
            "sampling noise. LGG sensitivity collapses to 7.1%", True
        ),
        (
            " (vs. this same model's own 77.2±17.4% internally, ",
            WD_COLOR_INDEX.BRIGHT_GREEN
        ),
        ("Table VI", WD_COLOR_INDEX.BLUE),
        (
            " above, mean of 25 folds)",
            WD_COLOR_INDEX.BRIGHT_GREEN
        ),
        (
            ": 92.9% of true low-grade cases would be missed by the "
            "model's raw output alone.", True
        ),
        (
            " This is this paper's most clinically important finding: "
            "internal cross-validation cannot substitute for a genuinely "
            "independent cohort. It is why mandatory radiologist review "
            "(Fig. 1, Sec. IV-D) is a load-bearing safeguard, not a "
            "formality.",
            WD_COLOR_INDEX.RED
        ),
    ],
    sb=1, sa=1
)
h2("D. Clinical Safety")
body(
    [(
        "Model output feeds an elevated-sensitivity operating point, not "
        "the default 0.5 threshold. Every case -- especially "
        "model-predicted-LGG cases -- receives mandatory radiologist "
        "review before any treatment decision (Fig. 1). At the default "
        "threshold (reference only), 14.0% of HGG cases are missed and "
        "NPV(LGG)=58.2%.",
        WD_COLOR_INDEX.RED
    ), (
        " Isotonic recalibration nearly halves the HGG miss rate (41 to "
        "20 false negatives), at the cost of roughly doubling LGG false "
        "positives (19 to 30). Table VII reports the recalibrated, "
        "clinically recommended thresholds; none reaches 100% HGG "
        "sensitivity.",
        WD_COLOR_INDEX.RED
    )],
    sb=1, sa=1
)
tbl("VII", "Threshold operating points, isotonic-recalibrated (clinically recommended)",
    ["Target sens.", "Thresh.", "LGG spec.", "PPV(HGG)", "NPV(LGG)"],
    [
        ["90%", "0.650", "60.5%", "89.8%", "62.2%"],
        ["95%", "0.318", "26.3%", "83.4%", "64.5%"],
        ["99%", "0.166", "9.2%", "80.8%", "77.8%"],
    ])
body(
    [(
        "No threshold reaches perfect HGG sensitivity: even at 99% "
        "target sensitivity, NPV(LGG) is only 77.8%, so a predicted-LGG "
        "result must never rule out HGG on its own. These operating "
        "points are acceptable only under mandatory radiologist review, "
        "not for independent diagnosis.",
        True
    ), (
        " Sec. IV-C2's external validation, where LGG sensitivity fell "
        "to 7.1%, shows why that review requirement is not optional.",
        WD_COLOR_INDEX.RED
    )],
    sb=1, sa=1
)
body(
    "Because pooled ECE/Brier can mask degraded calibration within a "
    "specific site, given this paper's own site/vintage confound "
    "(Sec. IV), we check this directly: "
    "each subject's already-computed out-of-fold probability is "
    "joined to its site group and ECE/Brier recomputed within each "
    "group (`calibration_by_site.py`, no retraining).",
    sb=1, sa=1, highlight=True
)
tbl("VIII", "Calibration by site/vintage group, worst two vs. pooled (uncalib. / isotonic-calib. ECE)",
    ["Site", "n", "ECE raw", "ECE cal."],
    [
        ["2013", "30", "0.2245", "0.1925"],
        ["TCIA", "167", "0.1875", "0.1375"],
        ["**Pooled (all 4 sites)**", "**369**", "**0.1160**", "**0.0713**"],
    ],
    highlight=False, caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    [
        (
            "Calibration is not uniform across sites: 2013 and TCIA -- the two "
            "groups with genuine LGG diversity, where a calibrated probability "
            "is clinically load-bearing -- remain markedly worse-calibrated "
            "than pooled even after recalibration. Calibration, like AUC, "
            "requires external validation before being trusted under a real "
            "site shift:", False
        ),
        (" ", False),
        ("Table VI's", WD_COLOR_INDEX.BLUE),
        (
            " external ECE (0.045) is numerically "
            "favorable, even below this control's own internal ECE (0.113),",
            WD_COLOR_INDEX.BRIGHT_GREEN
        ),
        (
            " but must not be read as evidence of calibration "
            "transfer -- that cohort's severe class imbalance and near-total "
            "LGG failure (7.1%) mean an aggregate metric can look fine while "
            "badly miscalibrated for the class that matters clinically. This "
            "calibrator was fit and evaluated entirely within BraTS 2020 and "
            "has never been refit or evaluated on an external cohort.", False
        ),
    ],
    sb=1, sa=1, highlight=False
)
fig(FIG / "fig_clinical_workflow_v2.png", width_in=3.35,
    caption_text="Fig. 1. Intended deployment: model output feeds an "
                 "elevated-sensitivity threshold, then mandatory radiologist "
                 "review -- decision support, not autonomous diagnosis.")
h2("E. Measured Computational Efficiency")
tbl("IX", "Measured cost, CPU-only development hardware (no GPU available)",
    ["Metric", "Value"],
    [
        ["FLOPs (batch=1)", "0.405 GFLOPs"],
        ["Checkpoint size (state_dict)", "20.4 MB"],
        ["CPU latency, batch=1 (4 threads)", "85.2 ± 13.9 ms"],
        ["CPU latency, batch=8 (4 threads)", "~50.3 ms/sample"],
    ], caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    "Sub-second per-sample latency on a 4-thread laptop-class CPU is "
    "practical for the non-real-time, single-case triage workflow of "
    "Fig. 1, where a radiologist review step already follows inference "
    "(GPU latency was not measured, since none was available in this "
    "environment). This compute profile -- a 20.4 MB checkpoint, "
    "sub-100 ms, no GPU dependency -- is the basis for this paper's "
    "consumer- and edge-electronics relevance beyond conventional "
    "cloud-hosted inference: portable bedside/field devices, edge AI "
    "deployments running locally for latency/privacy/connectivity "
    "reasons, telemedicine workstations on commodity hardware, and "
    "resource-constrained settings where neither GPU hardware nor "
    "reliable broadband can be assumed. The evaluation framework "
    "proposed here (leakage-free metadata, calibration, quantified "
    "confounds) is precisely the additional rigor such non-cloud "
    "settings need before a lightweight model's output can be trusted "
    "at the point of care.",
    sb=1, sa=1
)
h2("F. Comparison to Recent Literature")
tbl("X", "Comparison to recent literature",
    ["Work", "Dataset", "AUC/Acc"],
    [
        ["Chen et al. [22] 2025", "Multi-center, 1800+ pts", "MCC +4.1% vs. baseline"],
        ["Shi et al. [23] 2025", "TCGA+UCSF+NTUA, 905 pts", "0.90 (int.) / 0.83-0.88 (ext.)"],
        ["GliomaCNN [24] 2024", "BraTS20", "~99.2% (protocol unconfirmed)"],
        ["**Ours**", "**BraTS20**", "**0.8978±0.045 (leakage-free, seg.-free, 5-seed pooled)**"],
    ], caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    "Our AUC is lower than every individually comparable figure, "
    "sometimes widely; Shi et al. [23] is, to our knowledge, the "
    "strongest evaluation here (genuinely external, multi-center), and "
    "its externally validated range (0.83-0.88) sits closer to our "
    "result than any BraTS-only comparison. Several BraTS-only figures "
    "in this literature, including [24], are not confirmed "
    "patient-level-CV -- evidence of where this literature's protocols "
    "generally stand, not a claim of superiority.",
    sb=1, sa=1
)
h2("G. Explainability")
tbl("XI", "Dice overlap, explanation map vs. tumor mask (n=369)",
    ["Method", "Overall", "Correct", "Incorrect"],
    [
        ["Grad-CAM 7x7", "0.113", "0.122", "0.067"],
        ["Grad-CAM 14x14", "0.114", "0.125", "0.065"],
        ["Model's own attention", "0.150", "0.151", "0.145"],
    ], caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    "Dice 0.11-0.15 overall -- coarse hemisphere localization, not "
    "precise delineation -- and meaningfully lower for misclassified "
    "subjects under both Grad-CAM variants. Per-modality occlusion "
    "attribution [21] shows T1 (non-contrast) unexpectedly outranks "
    "T1ce; every modality's importance roughly doubles for misclassified "
    "subjects, suggesting brittle single-channel reliance in errors "
    "rather than robust multimodal integration.",
    sb=1, sa=1
)
body(
    "Because this pattern might reflect dataset artifact, "
    "preprocessing bias, or unstable single-seed attribution rather "
    "than a robust modality effect, we run a controlled, replicated "
    "channel-ablation experiment before drawing any radiological "
    "interpretation. We retrain "
    "BrainFusionLiteV2 with each channel permanently zeroed (not "
    "post-hoc occlusion) across all 5 standard seeds (25 folds/modality) "
    "against the all-4-modality baseline (0.8978).",
    sa=1, highlight=True
)
tbl("XII", "Controlled per-modality ablation, 5-seed pooled (25 folds), vs. all-4 baseline",
    ["Zeroed", "Pooled AUC", "Delta", "Paired t p", "Holm-Bonf."],
    [
        ["**T1ce**", "**0.8542**", "**-0.0437**", "**<0.0001**", "**Survives**"],
        ["FLAIR", "0.9125", "+0.0146", "0.022", "No"],
        ["T2", "0.9146", "+0.0167", "0.045", "No"],
        ["T1", "0.8840", "-0.0138", "0.168", "No"],
    ],
    highlight=False, caption_highlight=WD_COLOR_INDEX.BLUE)
body(
    "The single-seed finding replicates and strengthens: withholding "
    "T1ce costs 4.4 pooled AUC points, the only comparison surviving "
    "Holm-Bonferroni correction -- T1ce is confirmed, not merely "
    "suggested, as the one modality this model cannot substitute for. "
    "FLAIR/T2's nominal, uncorrected improvement (p=0.02-0.04) does not "
    "survive correction and is read as noise, not evidence either "
    "modality is harmful. We avoid claiming mechanistic or radiological "
    "interpretability: this shows what this architecture, on this "
    "dataset, can and cannot substitute for, not a validated "
    "clinical-necessity claim for any MRI sequence generally.",
    sa=1, sb=1, highlight=False
)

# ===========================================================================
# V. DISCUSSION
# ===========================================================================
h1("V. Discussion and Limitations")
h2("A. Clinical Significance and Interpretation")
body(
    "A missed HGG delays aggressive treatment -- plausibly the more "
    "dangerous error -- which is why an elevated-sensitivity operating "
    "point with mandatory clinician review (Fig. 1) is the intended "
    "deployment mode; Sec. IV-D and IV-C2 already tie this to both the "
    "internal threshold analysis and the external 7.1% LGG sensitivity. "
    "Age's contribution is plausibly a genuine epidemiological prior "
    "(glioblastoma incidence peaks at 55-85) rather than a subtle "
    "image-independent signal; the model's own attention shows a "
    "smaller correct-vs-incorrect Dice gap than Grad-CAM, consistent "
    "with being conditioned on age alone -- a correlational reading of "
    "a single "
    "dataset and architecture, not a validated mechanistic claim.",
    sb=1, sa=1
)
h2("B. Limitations")
blt(
    "External validation tested only 2 of 4 MRI channels on one "
    "outside cohort -- it does not directly test the full 4-channel "
    "model, and one cohort cannot show how the gap generalizes "
    "elsewhere. This is this paper's most important limitation and "
    "finding at once.",
    highlight=False,
)
for lim in [
    "Cross-attention's edge over simpler fusion is not established at "
    "this sample size, and explainability (Dice 0.11-0.15) supports "
    "only coarse tumor localization, not mechanistic evidence. "
    "Calibration has been validated internally only, and is worse for "
    "sites with more grade diversity.",
    "The segmentation-free slice heuristic is a practical compromise, "
    "not a guarantee of picking the most informative slice. The "
    "cohort is glioma-only, lacks molecular markers, and a prospective "
    "clinician-in-the-loop trial of the workflow (Fig. 1) has not been "
    "run.",
]:
    blt(lim)
h2("C. A Positive Engineering Finding: Context Over Fusion Complexity")
body(
    [
        (
            "BrainFusionLiteV2 provides an inspectable, lightweight "
            "implementation of the proposed framework -- technically valid and "
            "verifiable by inspection (Sec. III-C), not proven superior to "
            "simpler fusion. The evidence does not show cross-attention "
            "superiority over simpler concatenation or FiLM, under either the "
            "oracle-slice or deployable segmentation-free protocol (",
            True
        ),
        ("Table II", WD_COLOR_INDEX.BLUE),
        (
            ") -- a positive engineering finding, not a limitation to explain "
            "away, since none of the framework's five evaluation conditions "
            "depend on cross-attention specifically. The multi-slice check "
            "(Sec. IV-A2) reinforces this from the other direction: giving the "
            "model more genuine input helped where making its fusion operator "
            "more sophisticated did not -- richer context, not fusion "
            "complexity, is what moved the needle. Cross-attention is retained "
            "nonetheless for a small, quantified cost (10.0% of parameters) and "
            "as a second, non-gradient explainability source (Sec. IV-G), not "
            "for an accuracy edge.",
            True
        ),
    ],
    sb=1, sa=1
)

# ===========================================================================
# VI. CONCLUSION
# ===========================================================================
h1("VI. Conclusion")
body(
    [
        (
            "This paper presents a deployment-oriented evaluation "
            "framework for trustworthy multimodal glioma grading. Of the "
            "several AUC values reported (",
            True
        ),
        ("Table I", WD_COLOR_INDEX.BLUE),
        (
            "), only pooled AUC=0.8978 (single-model, deployable) is "
            "primary; every other number is secondary, a stress test, "
            "or exploratory.",
            True
        ),
        (
            " None of these findings is specific to cross-attention "
            "fusion. BrainFusionLiteV2 is an inspectable implementation "
            "of the framework, not a claimed advance over simpler "
            "fusion. ",
            WD_COLOR_INDEX.RED
        ),
        (
            "Two audits matter more than the headline number.",
            True
        ),
        (
            " BraTS 2020 itself is site-confounded: a classifier using "
            "only site identity reaches 97.0% accuracy, above the "
            "model's own ~84%. So no result on this benchmark is safely "
            "interpretable without site controls.",
            WD_COLOR_INDEX.RED
        ),
        (
            " And external validation reveals a deployment gap internal "
            "cross-validation hides. The full four-channel model remains "
            "internally validated only; a matched two-channel control "
            "drops from 0.906 internally to 0.784 on an independent "
            "hospital cohort, with low-grade sensitivity collapsing to "
            "7.1%.",
            WD_COLOR_INDEX.RED
        ),
        (
            " Together, these are sufficient grounds for concluding this "
            "model is not yet clinically ready for standalone use. ",
            True
        ),
        (
            "An exploratory multi-slice variant reaches this paper's best "
            "point estimate (0.9331) but is not significantly better. We "
            "report this mixed picture plainly and position "
            "BrainFusionLiteV2 as triage/second-reader decision support "
            "requiring mandatory clinician review, not autonomous "
            "diagnosis.", False
        ),
    ],
    sb=1
)

unnumbered_heading("Acknowledgment")
body(
    [(
        "The authors thank the BraTS 2020 challenge organizers for the "
        "publicly available dataset. Code, fixed patient-to-fold splits, "
        "and checkpoint hashes are provided in the accompanying "
        "repository so every reported number can be independently "
        "verified.",
        True
    )],
    indent=False, sa=1
)

# ===========================================================================
# REFERENCES
# ===========================================================================
unnumbered_heading("References")
refs_block([
    "Q. T. Ostrom et al., \"CBTRUS Statistical Report,\" Neuro-Oncology, 23(Suppl 3), 2021.",
    "D. N. Louis et al., \"The 2021 WHO Classification of CNS Tumors,\" Neuro-Oncology, 23(8), 2021.",
    "H. H. Sultan et al., \"Multi-classification of brain tumor images using deep neural network,\" IEEE Access, 7, 2019.",
    "I. Hussain et al., \"Multi-grade brain tumor classification using deep CNN,\" J. Comput. Sci., 30, 2019.",
    "P. Afshar et al., \"Brain Tumor Type Classification via Capsule Networks,\" IEEE ICIP, 2018.",
    "N. Ghassemi et al., \"Deep NN with GAN pre-training for brain tumor classification,\" Biomed. Signal Process. Control, 57, 2020.",
    "A. Dosovitskiy et al., \"An Image is Worth 16x16 Words,\" ICLR, 2021.",
    "M. Tan and Q. V. Le, \"EfficientNet: Rethinking Model Scaling,\" ICML, 2019.",
    "A. Cheerla and O. Gevaert, \"Deep learning for pan-cancer prognosis prediction,\" Bioinformatics, 35(14), 2019.",
    "S. C. Huang et al., \"Fusion of medical imaging and EHR using deep learning,\" NPJ Digital Medicine, 3(1), 2020.",
    "P. Mobadersany et al., \"Predicting cancer outcomes from histology and genomics,\" PNAS, 115(13), 2018.",
    "R. J. Chen et al., \"Multimodal Co-Attention Transformer for Survival Prediction,\" ICCV, 2021.",
    "X. Li et al., \"Cross-modal attention for multi-modal image segmentation,\" IEEE TPAMI, 44(9), 2022.",
    "A. Vaswani et al., \"Attention is All You Need,\" NeurIPS, 30, 2017.",
    "R. R. Selvaraju et al., \"Grad-CAM,\" ICCV, 2017.",
    "W. Sun et al., \"Performance of deep learning algorithms to distinguish HGG from LGG: a systematic review and meta-analysis,\" iScience, 26(6), 2023.",
    "B. H. Menze et al., \"The Multimodal Brain Tumor Image Segmentation Benchmark (BraTS),\" IEEE TMI, 34(10), 2015.",
    "S. Bakas et al., \"Advancing the Cancer Genome Atlas Glioma MRI Collections,\" Sci. Data, 4, 2017.",
    "I. Loshchilov and F. Hutter, \"Decoupled Weight Decay Regularization,\" ICLR, 2019.",
    "E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville, \"FiLM: Visual Reasoning with a General Conditioning Layer,\" AAAI, 2018.",
    "M. D. Zeiler and R. Fergus, \"Visualizing and Understanding Convolutional Networks,\" ECCV, 2014.",
    "Q. Chen et al., \"Cooperative multi-task learning for glioma grading and molecular subtyping,\" Med. Image Anal., 2025.",
    "Y. Shi et al., \"Radiomics-based ML for glioma grading: a multicenter SHAP study,\" Transl. Cancer Res., 14(10), 2025.",
    "\"GliomaCNN: An Effective Lightweight CNN Model Using Explainable AI,\" CMES, 140(3), 2024.",
    "E. Calabrese et al., \"The UCSF Preoperative Diffuse Glioma MRI Dataset (UCSF-PDGM),\" Radiology: AI, 4(6), 2022.",
])

doc.save("BrainFusionLite_ICCE2026_6page.docx")
print("Saved -> BrainFusionLite_ICCE2026_6page.docx")
