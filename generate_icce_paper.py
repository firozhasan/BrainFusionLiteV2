"""
generate_icce_paper.py -- BrainFusionLite formatted for IEEE ICCE 2026
submission: two-column IEEE standard template, 6-page hard limit (ICCE 2026
Call for Papers: "Papers must be limited to six pages, including text,
references, tables and figures").

Formatted to match the official IEEE conference-template-letter.pdf
structural conventions precisely: title without a colon-subtitle (Xplore
does not index subtitles), up to 6 authors in a multi-column grid, run-in
bold-italic Abstract/Keywords, "TABLE I. CAPTION" above tables, "Fig. 1.
Caption." below figures, unnumbered ACKNOWLEDGMENT/REFERENCES headings,
copyright-line placeholder. The funding-footnote text box is omitted
per the template's own instruction ("If none, delete this text box") --
add it back if a real funding source applies.

Content is a further-condensed version of the full BrainFusionLite paper:
same real numbers throughout (no new experiments), prioritized for a
6-page budget rather than the earlier 7-page draft's fuller feature set.
The site-confound quantified bound is given early, prominent placement
per reviewer feedback identifying it as one of the paper's most original
contributions.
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
        # Marks text changed in response to the site-confound-elevation
        # reviewer round (2026-07-22) so the diff is visible on inspection.
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW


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
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width_in))
    if caption_text:
        cap_fig(caption_text)


def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def tbl(number_label, caption_text, headers, rows, font_size=7, highlight=False):
    """highlight=False shades every cell pale yellow instead of the default
    header blue, marking the whole table as newly added/changed in response
    to a specific reviewer round, the table-level equivalent of run-level
    text highlighting."""
    cap_table(f"Table {number_label}. {caption_text}", highlight=highlight)
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    hdr = t.rows[0].cells
    hdr_color = "FFF2AE" if highlight else "D9E2F3"
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        sf(r, size=font_size, bold=True)
        shade_cell(hdr[i], hdr_color)
    for row in rows:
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
            if highlight:
                shade_cell(cells[i], "FFFDE7")
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(5)
    return t


def refs_block(ref_list):
    for i, r in enumerate(ref_list, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.15)
        p.paragraph_format.first_line_indent = Inches(-0.15)
        p.paragraph_format.space_after = Pt(1)
        run = p.add_run(f"[{i}] {r}")
        sf(run, size=8)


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
    "A Deployment-Oriented Evaluation Framework for Trustworthy "
    "Multimodal Brain Tumor Grading, Realized in BrainFusionLiteV2"
)
author_grid([
    {"name": "1st Author Name", "dept": "dept. name of organization", "org": "name of organization", "city": "City, Country", "email": "email address or ORCID"},
    {"name": "2nd Author Name", "dept": "dept. name of organization", "org": "name of organization", "city": "City, Country", "email": "email address or ORCID"},
    {"name": "3rd Author Name", "dept": "dept. name of organization", "org": "name of organization", "city": "City, Country", "email": "email address or ORCID"},
])
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
p.paragraph_format.space_before = Pt(10)
r = p.add_run("978-X-XXXX-XXXX-X/26/$XX.00 ©2026 IEEE")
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
            " Existing multimodal glioma-grading studies often report strong "
            "benchmark performance under evaluation protocols that differ from "
            "realistic deployment. We propose a deployment-oriented evaluation "
            "framework for "
            "multimodal glioma grading, implemented "
            "through BrainFusionLiteV2, a lightweight (5.27M-parameter) "
            "multimodal fusion architecture, and its multi-slice extension "
            "-- a case-study implementation of the framework, not a claimed "
            "architectural advance: the evidence does not show its "
            "cross-attention mechanism outperforming simpler concatenation "
            "or FiLM conditioning. ", True
        ),
        (
            "Under this framework, this paper's primary, single-model result "
            "is pooled AUC=0.898 for the deployable configuration (Table "
            "II-B states this explicitly against every secondary or "
            "exploratory number reported); an exploratory multi-slice "
            "ensemble extension reaches a higher point estimate, 0.933, but "
            "is not the paper's headline number and is not statistically "
            "distinguishable from the single-slice ensembles it is compared "
            "against. ", False
        ),
        (
            "Stated at a glance and in one place: primary single-model="
            "0.898, ensemble (untuned/tuned)=0.920/0.929, multi-slice "
            "(exploratory)=0.933, site-stress (stratified/"
            "leave-site-out)=0.847/0.853, external (2-channel control)="
            "0.784 -- Table II-A restates this hierarchy in full before "
            "any other result is introduced. ", True
        ),
        (
            "The full four-channel deployable model above remains "
            "internally validated only. Because our external cohort "
            "(UCSF-PDGM) distributes only two of the four MRI channels, "
            "we built a matched two-channel control -- internally "
            "consistent with the four-channel model (0.906 vs. 0.898) "
            "-- and it is this control, not the primary model, that we "
            "evaluate externally: AUC drops from 0.906 internally to "
            "0.784 externally, with low-grade sensitivity collapsing to "
            "7% -- a real, quantified generalization gap rather than an "
            "untested limitation. ", True
        ),
        (
            "This framework further establishes that BraTS 2020 itself is "
            "structurally confounded: an image-blind classifier using only "
            "site/vintage identity reaches 97.0% accuracy, exceeding the "
            "trained model's own 83.7%, so no HGG/LGG result on this "
            "benchmark -- ours or any other model's -- can be safely "
            "interpreted as tumor-biology signal unless site or source "
            "effects are explicitly controlled for. ", False
        ),
        (
            "We "
            "position BrainFusionLiteV2 as a triage/second-reader "
            "decision-support tool, not an autonomous diagnostic system, and "
            "offer the evaluation framework demonstrated here -- including "
            "this honest external-validation result and the quantified site "
            "confound -- as this paper's "
            "central, transferable contribution.", False
        ),
    ]
)
abstract_kw(
    "Keywords",
    " brain tumor grading, multimodal fusion, cross-attention, data "
    "leakage, clinical decision support, explainable AI, BraTS."
)

# ===========================================================================
# I. INTRODUCTION
# ===========================================================================
h1("I. Introduction")
body(
    "This paper proposes a deployment-oriented evaluation framework "
    "for multimodal glioma grading, implemented through "
    "BrainFusionLiteV2, a lightweight multimodal fusion architecture "
    "practical on commodity consumer-grade hardware for portable, "
    "edge, and telemedicine deployment (Sec. IV-E), "
    "so that the accuracy reported below reflects what a deployed "
    "model would achieve, not an artifact of the evaluation protocol. "
    "Gliomas account for roughly 80% of malignant primary brain tumors; "
    "the WHO high-grade/low-grade (HGG/LGG) distinction directly "
    "determines treatment intensity, with HGG requiring immediate "
    "aggressive chemoradiotherapy [1], [2]. Automated grading from "
    "multi-parametric MRI (mp-MRI) promises faster, more consistent "
    "grading than manual reading, which suffers substantial "
    "inter-reader variability -- but existing multimodal glioma-grading "
    "studies frequently optimize benchmark accuracy under evaluation "
    "protocols that differ from real deployment, the problem this "
    "framework addresses directly: metadata observed only "
    "after treatment, attention modules that compute a fixed transform "
    "rather than genuine attention, and slice selection guided by "
    "expert masks unavailable at inference routinely inflate reported "
    "numbers beyond what a deployed model would actually achieve.",
    sb=2
)
body(
    [
        (
            "That framework is built "
            "around five such conditions, realized concretely in "
            "BrainFusionLiteV2: age-only metadata (the sole pre-treatment "
            "variable in this dataset), a fusion mechanism verifiable by "
            "inspection rather than assumed from its name, and intensity-only "
            "slice selection. A fourth condition proves just as important and "
            "is easy to miss: we show (Sec. IV-B) that a classifier given no "
            "image information at all, only a subject's site/vintage of "
            "origin, already reaches 97.0% accuracy on this cohort -- "
            "exceeding BrainFusionLiteV2's own -- meaning a large share of any "
            "model's achievable accuracy on this specific benchmark reflects "
            "dataset construction, not confirmed pathology, a confound "
            "internal cross-validation alone cannot detect. ", False
        ),
        (
            "We treat this as a central, structural finding about BraTS "
            "2020 itself, not only a limitation of this paper's model: "
            "unconstrained HGG/LGG benchmarking on BraTS 2020 as "
            "distributed is not safely interpretable as a pathology "
            "signal unless site or source effects are explicitly "
            "controlled for (Sec. IV-B). ", False
        ),
        (
            "Sec. IV-C responds "
            "with a genuine leave-site-out retraining, the closest proxy to "
            "external validation obtainable from a single dataset.", False
        ),
    ]
)
body(
    "The primary contribution of this paper is the deployment-oriented "
    "framework itself. BrainFusionLiteV2 provides the lightweight "
    "architectural realization of that framework -- including a "
    "multi-slice extension (Sec. IV-A3) evaluated under the identical "
    "framework to test whether its conclusions generalize -- and "
    "demonstrates that trustworthy deployment depends as much on "
    "evaluation methodology as on architectural design. None of the "
    "framework's five conditions is specific to cross-attention fusion "
    "(Sec. V-C); indeed, the finding that cross-attention does not "
    "reproducibly outperform simple concatenation is itself informative "
    "rather than only a disappointing result -- evidence that "
    "lightweight multimodal systems can be competitive without "
    "increasingly complex fusion, not merely a failure to beat a "
    "baseline."
)
fig(FIG / "fig_framework_overview.png", width_in=2.4,
    caption_text="Fig. 1. The paper's single narrative: a deployment-oriented "
                 "evaluation framework, realized concretely in BrainFusionLiteV2, "
                 "validated by the empirical findings that result.")
body(
    "BrainFusionLiteV2 is the lightweight architectural implementation "
    "through which the proposed deployment-oriented framework is "
    "instantiated and evaluated -- not a second, separate contribution "
    "alongside it. We state this plainly to remove any remaining "
    "impression otherwise: BrainFusionLiteV2 is a case-study "
    "implementation, not a claimed architectural advance, and the "
    "evidence in this paper does not show cross-attention superiority "
    "over simpler concatenation or FiLM conditioning (Sec. IV-A, "
    "Table III).",
    indent=False, sa=1, highlight=True
)
body("This paper's contributions follow directly from that single claim:", indent=False, sa=1)
body("Contribution 1. We propose a deployment-oriented evaluation framework for trustworthy multimodal glioma grading, integrating:", indent=False, sb=2, sa=1)
for item in [
    "A leakage-free metadata protocol restricted to age, with a "
    "quantified cost relative to a non-deployable retrospective upper "
    "bound.",
    "Segmentation-free slice selection with a quantified accuracy cost "
    "relative to an expert-mask oracle (Sec. IV-A).",
    "A two-seed, equal-budget statistical evaluation (paired t-test + "
    "Wilcoxon) methodology (Sec. V-C).",
    "A site-stratified stress test and a genuine leave-site-out "
    "retraining -- not a post-hoc stratified breakdown -- directly "
    "answering the reviewer request for a stricter leave-site/source-out "
    "validation (Sec. IV-B, IV-C).",
    "Full clinical-safety analysis and measured (not estimated) "
    "computational efficiency.",
]:
    blt(item)
blt(
    "Genuine external validation on an independent, different-"
    "institution cohort (UCSF-PDGM), not merely an internal proxy "
    "(Sec. IV-C2): zero retraining, reused training-fitted "
    "normalization constants. We state clearly that this evaluates a "
    "matched two-channel control, not the primary four-channel model, "
    "which remains internally validated only, because of the external "
    "cohort's channel availability.",
    highlight=True,
)
body("Contribution 2. We realize this framework through BrainFusionLiteV2, including a lightweight multi-slice extension that improves contextual representation while preserving computational efficiency:", indent=False, sb=2, sa=1)
for item in [
    "A corrected spatial cross-attention module verified to compute a "
    "genuine 49-token softmax, replacing an earlier degenerate "
    "single-token design (Sec. III-C) -- a validity fix, not a claim "
    "that this mechanism drives the model's accuracy.",
    "A lightweight multi-slice extension, MultiSliceBrainFusionLiteV2 "
    "(Sec. IV-A3), evaluated under the identical framework as the "
    "single-slice configuration, not as a separate contribution.",
    "Quantitative, failure-mode-inclusive explainability across all "
    "369 subjects.",
]:
    blt(item)
body("Contribution 3. Using this framework, we demonstrate that rigorous evaluation methodology and richer input context influence trustworthy deployment more than increasingly sophisticated fusion mechanisms:", indent=False, sb=2, sa=1)
for item in [
    "Fusion-mechanism choice contributes far less than metadata "
    "inclusion itself, and cross-attention's edge over concatenation is "
    "not reproducible -- an honest null result, not the headline claim.",
]:
    blt(item)
blt(
    "A quantified structural site/vintage confound that we report as a "
    "central finding, not only a limitation (Sec. IV-B): a trivial "
    "classifier using only site/vintage identity reaches 97.0% "
    "accuracy, exceeding the trained model's own 83.7% -- demonstrating "
    "that BraTS 2020, as publicly distributed, is not safely usable for "
    "unconstrained HGG/LGG benchmarking unless site or source effects "
    "are explicitly controlled for, a bound that applies to any "
    "classifier trained on this dataset, not only to this paper's "
    "model.",
)
for item in [
    "Leave-site-out results tracking the random-split figures closely "
    "in pooled terms (Sec. IV-C), though a mixed picture per-group -- "
    "2 of 4 held-out groups are one-class/near-one-class and "
    "uninterpretable, and the interpretable, large held-out group "
    "(TCIA) is a real weakness -- and a modest, not-quite-significant "
    "gain from the multi-slice configuration once ensembled (Sec. "
    "IV-A3).",
]:
    blt(item)
blt(
    "This paper's most clinically important finding (Sec. IV-C2): "
    "genuine external validation shows pooled AUC falling from 0.9058 "
    "internally to 0.7843 externally and LGG sensitivity collapsing to "
    "7.1%, directly confirming rather than merely acknowledging the "
    "limits of internal-only cross-validation. The 0.9058 figure is "
    "the matched two-channel control's own internal result, not the "
    "primary four-channel model's (0.8978): the full four-channel "
    "model remains internally validated only, since UCSF-PDGM's "
    "distributed channels do not permit evaluating it directly.",
    highlight=True,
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
    sb=2
)

# ===========================================================================
# III. METHODOLOGY
# ===========================================================================
h1("III. Proposed Deployment Framework")
body(
    "The proposed deployment framework is instantiated through the "
    "BrainFusionLiteV2 architecture, which serves as its lightweight "
    "implementation for all subsequent experiments. Sec. I proposes "
    "that framework's five conditions -- "
    "leakage-free metadata, a verifiable fusion mechanism, "
    "segmentation-free preprocessing, multi-seed statistical "
    "validation, and a quantified site-confound bound -- and each "
    "subsection below operationalizes one of them directly.",
    indent=False, sa=2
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
    "subjects) are grade-pure (Sec. IV-B) -- a structural fact about how "
    "the source collections were assembled, exploited below rather than "
    "left implicit.",
    sb=2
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
    "(Sec. IV-A3) partly mitigates this but remains a small, fixed "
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
    "to the single-slice model (Sec. IV-A3). A third configuration, "
    "restricted to 2 input channels (FLAIR+T1ce) instead of 4, exists "
    "purely to enable a fair external-validation comparison against a "
    "cohort that does not distribute native T1/T2 (Sec. IV-C2); it is "
    "otherwise architecturally identical.",
    sa=2
)
fig(FIG / "fig_ieee_architecture.png", width_in=3.1,
    caption_text="Fig. 2. Metadata (1 token) queries 49 real spatial image tokens, "
                 "giving a genuine multi-way softmax.")
tbl("I", "Parameter breakdown, BrainFusionLiteV2 (5,266,846 total)",
    ["Module", "Params", "%"],
    [
        ["EfficientNet-B0 backbone", "4,007,836", "76.1%"],
        ["Spatial token + pool proj.", "656,384", "12.5%"],
        ["Metadata MLP", "41,856", "0.8%"],
        ["Cross-attention (4h) + FFN", "527,104", "10.0%"],
        ["Classifier head", "33,154", "0.6%"],
    ])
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
tbl("II", "Hyperparameter configuration, all models",
    ["Hyperparameter", "Value"],
    [
        ["Optimizer / LR / weight decay", "AdamW / 3e-4 / 1e-4"],
        ["LR schedule", "CosineAnnealingLR"],
        ["Batch size / epochs", "8 / 10"],
        ["Embedding dim. / attn. heads", "256 / 4"],
        ["Dropout (proj./meta/cls.)", "0.3 / 0.2 / 0.3"],
        ["CV protocol / seeds", "StratifiedKFold k=5 / 42, 123"],
    ])

# ===========================================================================
# IV. RESULTS
# ===========================================================================
h1("IV. Results")
body(
    "Peer review asked us to simplify the result hierarchy even "
    "further: Table II-A gives every headline number in this paper "
    "at a glance, before any other result is introduced.",
    indent=False, sa=1, highlight=True
)
tbl("II-A", "Result hierarchy at a glance (see Table II-B for full context and role of each row)",
    ["Result", "AUC"],
    [
        ["Primary (single model)", "0.8978"],
        ["Ensemble (untuned / tuned)", "0.9202 / 0.9292"],
        ["Multi-slice (exploratory)", "0.9331"],
        ["Site-stress (stratified / leave-site-out)", "0.8466 / 0.8527"],
        ["External (2-channel control)", "0.7843"],
    ],
    highlight=True)
body(
    "One primary number is reported for the deployable configuration: "
    "pooled AUC=0.8978±0.0454 (5 seeds, age metadata, "
    "segmentation-free slices). "
    "All other numbers below are baselines, ablations, or comparisons, "
    "labeled as such.",
    indent=False, sa=2
)
body(
    "Because this section reports several further AUC values under "
    "different protocols -- ensembling, site-stratification, "
    "leave-site-out retraining, multi-slice extension, and external "
    "validation -- Table II-B states explicitly which tier each belongs "
    "to, so none is mistaken for a competing or inconsistent headline "
    "result. Only the primary row is the number the Abstract and "
    "Conclusion cite as this paper's main result.",
    indent=False, sa=2, highlight=False
)
tbl("II-B", "Result hierarchy -- primary vs. secondary, stress-test, and exploratory results",
    ["Tier", "Result", "Value"],
    [
        ["**Primary (headline)**", "**Deployable single-model**", "**0.8978±0.0454**"],
        ["Secondary (ensemble)", "Untuned / tuned 5-seed ensemble", "0.9202 / 0.9292"],
        ["Exploratory (multi-slice)", "Single model / ensembled", "0.9083 / 0.9331"],
        ["Stress test", "Site-stratified / leave-site-out", "0.8466 / 0.8527"],
        ["Confound bound", "Trivial site-identity classifier", "97.0% acc."],
        ["External (orthogonal check)", "2-ch. control, internal -> external", "0.9058 -> 0.7843"],
    ],
    highlight=False)
h2("A. Core Comparison and Cost of Removing the Segmentation Oracle")
tbl("III", "Core comparison (oracle slices, 2-seed pooled, n=10) and deployable result",
    ["Model", "Oracle slices", "Seg.-free (deployable)"],
    [
        ["Age-only MLP", "0.5734±0.073", "0.5734±0.073 (no image, slice-invariant)"],
        ["Image-only (EffNet-B0)", "0.9412", "0.8692 (Δ−0.072, p<.0001)"],
        ["Concat Fusion", "0.9385±0.035", "0.9071±0.036 (2-seed pooled)"],
        ["FiLM Fusion [20]", "0.9328±0.034", "0.9167±0.034 (2-seed pooled)"],
        ["**BrainFusionLiteV2**", "**0.9271±0.044**", "**0.8978±0.0454 (5-seed pooled)**"],
    ],
    highlight=False)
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
    sa=2, highlight=False
)
body(
    "Peer review asked for age-only, image-only, both fusion "
    "baselines, and BrainFusionLiteV2 in one main table under the "
    "deployable seg.-free protocol, not only oracle slices; we "
    "trained Concat and FiLM on seg.-free slices (seeds 42, 123, "
    "matching Table III's oracle-slice seed pair exactly) to fill "
    "that gap, rather than leaving it asserted. Under this real "
    "protocol both simpler mechanisms show a numerically larger, "
    "still non-significant, edge over BrainFusionLiteV2 (0.8926±0.054, "
    "seeds 42+123 matched) than under oracle slices: Concat by 1.45 "
    "points (p=0.222, Wilcoxon p=0.375) and FiLM by 2.41 points "
    "(p=0.078, Wilcoxon p=0.131), matched exactly by seed and fold -- "
    "extending, not reversing, Sec. V-C's null fusion-mechanism "
    "finding under the protocol this paper actually deploys.",
    sa=2, highlight=False
)
fig(FIG / "fig_ieee_main_result.png", width_in=3.1,
    caption_text="Fig. 3. Image-only collapses without oracle slices; "
                 "BrainFusionLiteV2 (0.8864±0.0634 seed 42, 0.8978±0.0454 "
                 "pooled 5-seed, seg.-free) is the deployable "
                 "result.")
tbl("IV", "Per-fold results, deployable configuration (seg.-free, seed 42)",
    ["Fold", "1", "2", "3", "4", "5", "Mean±Std"],
    [
        ["AUC", "0.814", "0.923", "0.808", "0.962", "0.925", "0.8864±0.0634"],
    ])
body(
    "This deployable seg.-free result shows a "
    "0.808-0.962 fold spread wider than any fusion-mechanism "
    "difference in this paper, so we repeat the full pipeline across 5 "
    "independent seeds (25 folds total, Table IV-B).",
    sb=2, sa=1
)
tbl("IV-B", "Deployable seg.-free pipeline, repeated across 5 independent seeds",
    ["Seed", "Mean AUC"],
    [
        ["42", "0.893"],
        ["123", "0.892"],
        ["2024", "0.900"],
        ["3407", "0.904"],
        ["9999", "0.900"],
        ["**Pooled (25 folds)**", "**0.8978±0.0454**"],
    ])
body(
    "Between-seed spread is 0.0120 AUC (1.3% of the pooled mean) "
    "despite each seed reassigning every patient to a different fold "
    "and reinitializing every model from scratch, confirming the "
    "deployable result generalizes across independent patient-to-fold "
    "assignments. GPU "
    "nondeterminism separately means even a fixed seed is not "
    "perfectly reproducible on this hardware, which is why the pooled "
    "figure, not any single seed, is the result that should be cited.",
    sb=1, sa=2
)
h2("A2. Seed Ensembling and Hyperparameter Tuning")
body(
    "Two further, leakage-free attempts to improve on the single-model "
    "0.8978: (1) averaging the 5 seeds' out-of-fold predictions -- valid "
    "because each seed's StratifiedKFold holds every subject out exactly "
    "once, so no retraining or label peeking occurs -- raises pooled AUC "
    "to 0.9202 (Acc 87.0%, HGG/LGG sens. 0.884/0.816); (2) tuning "
    "(lr, epochs) on a dedicated inner 80/20 split (seed=12345, distinct "
    "from every outer CV seed) selects lr=3e-4/epochs=20 over the "
    "original epochs=10 default, and retraining the full outer 5-seed "
    "protocol under this config gives pooled AUC=0.9117±0.0447 -- "
    "overlapping the untuned CI, so the epoch increase alone is not a "
    "clear single-model win. Ensembling the 5 tuned models reaches "
    "AUC=0.9292 (Acc 88.6%), but LGG sensitivity falls to 0.724 from "
    "0.816: extra epochs shift the boundary toward the majority (HGG) "
    "class, trading minority-class detection for aggregate accuracy. "
    "We report both ensembles rather than one headline number -- the "
    "untuned ensemble is the more balanced operating point, the tuned "
    "ensemble the higher-AUC one -- and note neither supersedes the "
    "single-model 0.8978 that Secs. IV-B onward are anchored to.",
    sa=2
)
tbl("IV-C", "Untuned vs. tuned 5-seed ensembles (leakage-free OOF averages)",
    ["Ensemble", "AUC", "Acc.", "HGG sens.", "LGG sens.", "ECE"],
    [
        ["Untuned (10 ep. x 5 seeds)", "0.9202", "0.870", "0.884", "0.816", "0.083"],
        ["Tuned (20 ep. x 5 seeds)", "**0.9292**", "**0.886**", "**0.928**", "0.724", "**0.046**"],
    ])
h2("A3. Applying the Framework Again: A Multi-Slice Check")
body(
    "As a brief check that the framework's conclusions generalize "
    "beyond the fusion-mechanism question above -- not an independent "
    "architectural contribution -- MultiSliceBrainFusionLiteV2 "
    "(architecture: Sec. III-C) is evaluated here for the first time. "
    "An "
    "earlier untrained probe motivated this check (+0.006 AUC); the "
    "model here is trained end-to-end across the same 5-seed protocol "
    "as Table IV-B.",
    indent=False, sa=2
)
tbl("IV-D", "Multi-slice extension vs. single-slice pipeline, single-model and seed-ensembled",
    ["Configuration", "Pooled AUC", "Acc.", "LGG sens."],
    [
        ["Single-slice, single model (Table IV-B)", "0.8978±0.0454", "0.837", "0.750"],
        ["Multi-slice, single model", "0.9083±0.0443", "--", "--"],
        ["Single-slice, ensembled, untuned", "0.9202", "0.870", "0.816"],
        ["Single-slice, ensembled, tuned", "0.9292", "0.886", "0.724"],
        ["**Multi-slice, ensembled**", "**0.9331**", "**0.894**", "**0.842**"],
    ])
body(
    "The single-model gain (paired t p=0.076, Wilcoxon p=0.098) and the "
    "ensemble's lead over both single-slice ensembles (paired "
    "bootstrap p=0.167 and p=0.747) are directionally consistent but "
    "neither reaches conventional significance. We treat 0.9331 as "
    "this paper's best point estimate -- notably the only "
    "configuration improving LGG sensitivity alongside accuracy rather "
    "than trading one for the other -- not a significantly better or "
    "headline number: every mechanism analysis elsewhere in this paper "
    "remains anchored to the single-model figure (0.8978).",
    sb=1, sa=2
)
h2("B. Site-Stratified Stress Test: A Structural Confound, Not Only a Limitation")
tbl("V", "Site-stratified performance, pooled out-of-fold predictions",
    ["Site", "n", "HGG", "LGG", "AUC", "Acc."],
    [
        ["2013", "30", "20", "10", "0.670", "0.767"],
        ["CBICA", "88", "88", "0", "undef.", "0.955"],
        ["TCIA", "167", "102", "65", "0.810", "0.755"],
        ["BraTS2020-new", "84", "83", "1", "0.24 (n=1 LGG)", "0.905"],
        ["**Overall (pooled)**", "**369**", "**293**", "**76**", "**0.847**", "**0.837**"],
    ])
body(
    "All 11 of 11 TCGA tissue-source-sites in the TCIA-sourced subset "
    "are grade-pure (7 entirely HGG, 4 entirely LGG, zero mixed), and a "
    "further 84 subjects present only in the 2020 release (no legacy "
    "site code) are 98.8% HGG -- an even purer confound than CBICA. "
    "This bound is "
    "computed purely from site identity and grade labels: a trivial "
    "classifier predicting "
    "the majority grade of a subject's known site/vintage is correct "
    "for all 88 CBICA (all-HGG), all 167 TCIA, and 83/84 BraTS2020-new "
    "subjects, plus 20/30 in the 2013 cohort (majority-vote, no finer "
    "site code available) -- 358/369 = 97.0% accuracy using site "
    "identity alone, no image required. The trained model's actual "
    "pooled accuracy is 83.7% (Table V) -- the trivial "
    "shortcut still "
    "exceeds it, by 13.3 points, and accounts for more correct "
    "classifications (358) than the model achieves (309); a chi-square "
    "test formalizes this as chi2(3,n=369)=79.4, p=4.1e-17, Cramer's "
    "V=0.464. A Kruskal-Wallis test "
    "finds no site effect on age, "
    "including HGG-only (p=0.30) "
    "-- age is not a second site-shortcut channel. This bound applies "
    "mechanically to any classifier trained on BraTS 2020 as "
    "distributed, including prior literature (Sec. IV-F), and to our "
    "knowledge has not been reported elsewhere.",
    sb=2, sa=2
)
body(
    "We state this plainly, as a central finding of this evaluation "
    "rather than only a limitation confined to this paper's own model: "
    "BraTS 2020, as publicly distributed, is structurally problematic "
    "for unconstrained HGG/LGG grade-classification benchmarking unless "
    "site or source-collection effects are explicitly controlled for or "
    "reported. This is a property of how the dataset was assembled, not "
    "of any specific model evaluated on it, including ours; no accuracy "
    "number reported on this benchmark -- in this paper or elsewhere in "
    "this literature -- should be read as evidence of learned "
    "grade-discriminative pathology without an accompanying "
    "site-stratified or leave-site-out check of the kind performed here "
    "and in Sec. IV-C.",
    sb=1, sa=2, highlight=False
)
h2("C. Leave-Site-Out Validation")
tbl("VI", "Leave-site-out CV, BrainFusionLiteV2 (seg.-free); protocol identical to Table IV",
    ["Held-out", "n", "HGG", "LGG", "AUC", "Acc.", "LGG sens."],
    [
        ["2013", "30", "20", "10", "0.805", "0.833", "0.700"],
        ["BraTS2020-new", "84", "83", "1", "0.627", "0.940", "0.00 (n=1)"],
        ["CBICA", "88", "88", "0", "undef.", "0.989", "undef. (n=0)"],
        ["TCIA", "167", "102", "65", "0.704", "0.611", "0.862"],
        ["**Pooled**", "**369**", "**293**", "**76**", "**0.853**", "**0.794**", "**0.829**"],
    ],
    highlight=False)
body(
    "Responding directly to the reviewer request for a stricter "
    "leave-site/source-out validation, we retrain the deployable model "
    "four times, each time holding one entire site out of training, "
    "sampler, and loss computation -- unlike Table V, which only "
    "re-stratifies an already-trained, randomly-split model's "
    "predictions by site. Pooled AUC (0.853) and LGG "
    "sensitivity (82.9%) are close to the random-split figures "
    "(0.847, 75.0%), though TCIA alone still shows reduced HGG "
    "sensitivity (45.1%).",
    sb=2, sa=1
)
body(
    "We discuss this held-out-site unevenness explicitly rather than "
    "let the pooled figure alone speak for site-invariance: two of "
    "the four held-out groups are one-class or near-one-class by "
    "construction (CBICA: 0 LGG, AUC undefined; BraTS2020-new: 1 LGG, "
    "AUC and LGG sensitivity statistically uninterpretable point "
    "estimates) and cannot themselves demonstrate site-invariant "
    "discrimination. Only 2013 and TCIA have genuine LGG diversity; "
    "of those two, TCIA -- the largest held-out group -- is the "
    "weaker result. Because AUC is undefined or unstable for half of "
    "the four groups, this experiment shows partial robustness at "
    "the sites where the test is actually interpretable, not uniform "
    "site-invariance, and is not a substitute for genuine external "
    "validation: Sec. IV-C2 reports exactly that separately, on a "
    "cohort where every subject provides an interpretable "
    "measurement.",
    sa=1, sb=1, highlight=False
)
h2("C2. Genuine External Validation (UCSF-PDGM)")
body(
    "We state this plainly and centrally, not as a footnote: the full "
    "four-channel deployable model this paper reports as its primary "
    "result (0.8978, Table IV-B) remains internally validated only "
    "and has never been evaluated on a genuinely external cohort. The "
    "externally-validated result below is for a separate, matched "
    "two-channel (FLAIR+T1ce) control, built specifically because "
    "UCSF-PDGM does not distribute native T1 or T2 -- not a claim, "
    "direct or implied, that the primary four-channel model itself "
    "has been externally validated. Every external-validation number "
    "in this paper refers to this two-channel control.",
    indent=False, sa=1, highlight=True
)
body(
    "Sec. IV-C's leave-site-out protocol is the strictest internal test "
    "available, but all four site groups still share BraTS 2020's own "
    "acquisition pipeline. We additionally evaluate, with zero "
    "retraining, on UCSF-PDGM [27], a different institution's cohort "
    "(n=495, no subject overlap, verified by ID). The Kaggle mirror used "
    "distributes only FLAIR+T1ce+segmentation (no native T1/T2), so we "
    "trained a matched FLAIR+T1ce-only control on BraTS 2020 (5 seeds x "
    "5 folds, Sec. III-C) rather than zero-pad missing channels for an "
    "unfair test; this control's internal pooled AUC (0.9058±0.0294) "
    "matches the full 4-channel model.",
    indent=False, sa=2
)
tbl("VI-B", "Genuine external validation: BraTS-trained FLAIR+T1ce control on UCSF-PDGM (n=495)",
    ["", "Internal (BraTS)", "External (UCSF-PDGM)"],
    [
        ["Pooled/grand AUC", "0.9058±0.0294", "**0.7843** [0.726, 0.838]"],
        ["HGG / LGG sens.", "--", "0.961 / **0.071**"],
    ],
    highlight=False)
body(
    "A paired bootstrap (10,000 resamples) gives 95% CI [0.726, 0.838] "
    "for the external AUC -- not reaching the internal estimate "
    "(0.9058), confirming a real ~12-point generalization gap. LGG "
    "sensitivity collapses to 7.1% (vs. 75.0% on BraTS's own "
    "random-split). Seed 42 transferred notably worse (mean external "
    "AUC 0.686, one fold at exact chance) than seeds 123/2024/3407/9999 "
    "(cluster ~0.75), despite unremarkable internal performance -- "
    "internal fold performance did not predict external transfer. We "
    "regard this as this paper's most clinically important finding: it "
    "directly confirms, rather than merely acknowledges, that internal "
    "cross-validation cannot substitute for a genuinely independent "
    "cohort.",
    sb=1, sa=1
)
body(
    "We tie this number directly to this paper's clinical-safety "
    "conclusion (Sec. IV-D, V-A) rather than leaving it as a "
    "generalization-gap statistic alone: an LGG sensitivity of 7.1% "
    "means that, under conditions resembling this external cohort, "
    "92.9% of true LGG subjects would be misclassified as HGG by "
    "this model's raw probabilities -- a failure rate far below any "
    "internal operating point this paper reports, and by itself "
    "sufficient grounds for concluding that BrainFusionLiteV2 is not "
    "clinically ready for standalone or unsupervised use. This is "
    "precisely why mandatory radiologist review (Fig. 4) is not a "
    "formality but a load-bearing safeguard.",
    sb=1, sa=2, highlight=True
)
h2("D. Clinical Safety")
body(
    "Model output feeds an elevated-sensitivity operating point, not "
    "the default 0.5 threshold, and every case -- especially "
    "model-predicted-LGG cases -- receives mandatory radiologist "
    "review before any treatment decision. The default-threshold "
    "numbers below (Table VII) are reported for reference and "
    "calibration comparison only, not as this paper's recommended "
    "operating point; Table VIII's elevated-sensitivity thresholds, "
    "on isotonic-recalibrated probabilities, are the clinically "
    "selected operating points this paper actually recommends.",
    sb=1, sa=2, highlight=False
)
tbl("VII", "Pooled confusion matrix at default threshold (n=369, reference only)",
    ["", "Pred. LGG", "Pred. HGG", "Recall"],
    [
        ["True LGG (76)", "57", "19", "75.0%"],
        ["True HGG (293)", "**41**", "252", "86.0%"],
    ])
body(
    "14.0% of HGG cases are missed at the default threshold "
    "(41/293); NPV(LGG)=58.2%. ECE=0.116, "
    "Brier=0.138. Isotonic recalibration (leakage-safe, nested across "
    "folds) cuts ECE to 0.071 and, more clinically, nearly halves the "
    "HGG miss rate (41 to 20 FN) at the cost of roughly doubling LGG "
    "false positives (19 to 30) -- a real, retraining-free improvement "
    "we recommend adopting. No threshold reaches 100% "
    "HGG sensitivity (Table VIII).",
    sb=2, sa=2
)
tbl("VIII", "Threshold operating points, isotonic-recalibrated (clinically recommended)",
    ["Target sens.", "Thresh.", "LGG spec.", "PPV(HGG)", "NPV(LGG)"],
    [
        ["90%", "0.650", "60.5%", "89.8%", "62.2%"],
        ["95%", "0.318", "26.3%", "83.4%", "64.5%"],
        ["99%", "0.166", "9.2%", "80.8%", "77.8%"],
    ])
body(
    "No threshold reaches perfect HGG sensitivity, and we do not "
    "claim one exists: even at 99% target HGG sensitivity, NPV(LGG) "
    "reaches only 77.8%, meaning roughly one in five subjects "
    "predicted LGG at this threshold could still be HGG. A "
    "model-predicted-LGG result must never be treated as ruling out "
    "HGG on its own: every case, and predicted-LGG cases "
    "specifically, requires mandatory radiologist review. These "
    "safety numbers are acceptable only under exactly this "
    "triage/second-reader deployment with mandatory review -- they "
    "are not strong enough for independent diagnosis or treatment "
    "planning, and we make no such claim. This is not only an "
    "internal-threshold caution: Sec. IV-C2's genuine external "
    "validation shows LGG sensitivity collapsing to 7.1% on an "
    "independent cohort, a substantially more severe failure than "
    "any internal operating point above, and we tie this paper's "
    "clinical-safety statement directly to that external result -- "
    "on the evidence available today, internal and external, "
    "BrainFusionLiteV2 is not clinically ready for standalone or "
    "unsupervised use.",
    sb=1, sa=2, highlight=True
)
body(
    "Peer review separately noted that pooled ECE/Brier could mask "
    "degraded calibration within a specific site, given this paper's "
    "own site/vintage confound (Sec. IV-B). We check this directly: "
    "each subject's already-computed out-of-fold probability is "
    "joined to its site group and ECE/Brier recomputed within each "
    "group (`calibration_by_site.py`, no retraining).",
    sb=1, sa=1, highlight=False
)
tbl("VIII-B", "Calibration by site/vintage group (uncalibrated / isotonic-calibrated)",
    ["Site", "n", "ECE raw", "ECE cal.", "Brier raw", "Brier cal."],
    [
        ["2013", "30", "0.2245", "0.1925", "0.2130", "0.1942"],
        ["BraTS2020-new", "84", "0.0997", "0.0977", "0.0798", "0.0490"],
        ["CBICA", "88", "0.0632", "0.0806", "0.0336", "0.0179"],
        ["TCIA", "167", "0.1875", "0.1375", "0.2081", "0.1812"],
        ["**Pooled**", "**369**", "**0.1160**", "**0.0713**", "**0.1377**", "**0.1132**"],
    ],
    highlight=False)
body(
    "Calibration is not uniform across sites: 2013 and TCIA -- the "
    "two groups with genuine LGG diversity, where a calibrated "
    "probability is clinically load-bearing -- remain markedly "
    "worse-calibrated than pooled even after recalibration (ECE "
    "0.1925, 0.1375 vs. 0.0713 pooled), and recalibration does not "
    "consistently help the grade-pure groups (CBICA's ECE is "
    "nominally worse after recalibration). Calibration, like AUC, "
    "requires external validation before being trusted under a real "
    "site shift: Sec. IV-C2's external ECE=0.045 (Table VI-B) is "
    "numerically favorable but must not be read as evidence of "
    "calibration transfer -- that cohort's severe class imbalance "
    "and near-total LGG failure (7.1% sensitivity) there mean an "
    "aggregate metric can look fine while being badly miscalibrated "
    "for the class that matters clinically. This paper's isotonic "
    "calibrator was fit and evaluated entirely within BraTS 2020 and "
    "has never been refit or evaluated on an external cohort.",
    sb=1, sa=2, highlight=False
)
fig(FIG / "fig_clinical_workflow.png", width_in=3.1,
    caption_text="Fig. 4. Intended deployment: model output feeds an "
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
    ])
body(
    "Sub-second per-sample latency on a 4-thread laptop-class CPU is "
    "practical for the non-real-time, single-case triage workflow of "
    "Fig. 4, where a radiologist review step already follows inference. "
    "GPU latency was not measured, since none was available in this "
    "environment -- stated explicitly rather than estimated.",
    sb=2, sa=2
)
body(
    "This compute profile is the basis for this paper's consumer- and "
    "edge-electronics relevance, not only conventional cloud-hosted "
    "inference: a 20.4 MB checkpoint running sub-100 ms "
    "inference on a 4-thread consumer CPU with no GPU dependency "
    "targets the hardware profile of (i) portable diagnostic "
    "systems -- handheld or cart-based imaging-adjacent devices used "
    "at the bedside or in field settings, where a discrete GPU and "
    "large power budget are impractical; (ii) edge AI deployments, "
    "where inference must run locally on the acquisition device or an "
    "attached embedded system rather than round-tripping to a "
    "datacenter, for latency, privacy, and connectivity reasons; "
    "(iii) telemedicine workstations running diagnostic-support "
    "software on commodity consumer-grade laptops or thin clients "
    "without dedicated ML infrastructure; and (iv) resource-"
    "constrained medical devices more broadly, including "
    "low- and middle-income-setting deployments where neither GPU "
    "hardware nor reliable broadband can be assumed. The evaluation "
    "framework proposed here (leakage-free "
    "metadata, calibration, quantified confounds) is precisely the "
    "additional rigor such constrained, non-cloud deployment settings "
    "need before a lightweight model's output can be trusted at the "
    "point of care -- efficiency without evaluation rigor would only "
    "move an untrustworthy result onto cheaper hardware faster.",
    sa=2
)
h2("F. Comparison to Recent Literature")
tbl("X", "Comparison to recent literature",
    ["Work", "Dataset", "AUC/Acc"],
    [
        ["Chen et al. [22] 2025", "Multi-center, 1800+ pts", "MCC +4.1% vs. baseline"],
        ["Shi et al. [23] 2025", "TCGA+UCSF+NTUA, 905 pts", "0.90 (int.) / 0.83-0.88 (ext.)"],
        ["Xu et al. [24] 2024", "BraTS18/19", "0.985/0.966 (protocol unconfirmed)"],
        ["Wiley Xception [25] 2024", "382 cases", "Acc 92.7%, AUC 0.941 (single split)"],
        ["GliomaCNN [26] 2024", "BraTS20", "~99.2% (protocol unconfirmed)"],
        ["**Ours**", "**BraTS20**", "**0.8978±0.045 (leakage-free, seg.-free, 5-seed pooled)**"],
    ])
body(
    "Our AUC is lower than every individually comparable figure, "
    "sometimes widely; Shi et al. [23] is, to our knowledge, the "
    "strongest evaluation here (genuinely external, multi-center), and "
    "its externally validated range (0.83-0.88) sits closer to our "
    "result than any BraTS-only comparison. Neither [25] nor [26] is "
    "confirmed patient-level-CV. We read this as evidence of where this "
    "literature's protocols generally stand, not a claim of superiority.",
    sb=2, sa=2
)
h2("G. Explainability")
tbl("XI", "Dice overlap, explanation map vs. tumor mask (n=369)",
    ["Method", "Overall", "Correct", "Incorrect"],
    [
        ["Grad-CAM 7x7", "0.113", "0.122", "0.067"],
        ["Grad-CAM 14x14", "0.114", "0.125", "0.065"],
        ["Model's own attention", "0.150", "0.151", "0.145"],
    ])
body(
    "Dice 0.11-0.15 overall -- coarse hemisphere localization, not "
    "precise delineation -- and meaningfully lower for misclassified "
    "subjects under both Grad-CAM variants. Per-modality occlusion "
    "attribution [21] shows T1 (non-contrast) unexpectedly outranks "
    "T1ce; every modality's importance roughly doubles for misclassified "
    "subjects, suggesting brittle single-channel reliance in errors "
    "rather than robust multimodal integration.",
    sb=2, sa=2
)
body(
    "Peer review asked whether this surprising T1-over-T1ce pattern "
    "might reflect dataset artifact, preprocessing bias, or unstable "
    "single-seed attribution, and recommended a controlled "
    "channel-ablation experiment, replicated, before drawing any "
    "radiological interpretation. We retrain BrainFusionLiteV2 four "
    "times, each time with one channel permanently zeroed in both "
    "training and validation (not post-hoc occlusion), across all 5 "
    "of this paper's standard seeds (25 folds/modality), matched "
    "against the all-4-modality baseline (0.8978, Table IV-B).",
    sa=1, highlight=False
)
tbl("XI-B", "Controlled per-modality ablation, 5-seed pooled (25 folds), vs. all-4 baseline",
    ["Zeroed", "Pooled AUC", "Delta", "Paired t p", "Holm-Bonf."],
    [
        ["**T1ce**", "**0.8542**", "**-0.0437**", "**<0.0001**", "**Survives**"],
        ["FLAIR", "0.9125", "+0.0146", "0.022", "No"],
        ["T2", "0.9146", "+0.0167", "0.045", "No"],
        ["T1", "0.8840", "-0.0138", "0.168", "No"],
    ],
    highlight=False)
body(
    "The single-seed finding replicates and strengthens: withholding "
    "T1ce costs 4.4 pooled AUC points, highly significant and the "
    "only comparison surviving Holm-Bonferroni correction across this "
    "4-comparison family -- T1ce is confirmed, not merely suggested, "
    "as the one modality this model cannot substitute for. FLAIR/T2's "
    "nominal, uncorrected improvement from removal (p=0.02-0.04) does "
    "not survive correction and we read it as noise-level, not "
    "evidence either modality is harmful. We avoid claiming "
    "mechanistic or radiological interpretability from this evidence: "
    "it shows what this architecture, on this dataset, can and "
    "cannot substitute for, not a validated clinical-necessity claim "
    "for any MRI sequence in glioma grading generally.",
    sa=1, sb=1, highlight=False
)

# ===========================================================================
# V. DISCUSSION
# ===========================================================================
h1("V. Discussion and Limitations")
h2("A. Clinical Significance and Interpretation")
body(
    "A missed HGG delays aggressive treatment for a tumor with "
    "median survival in months -- plausibly the more dangerous error "
    "than a false-positive LGG -- which is why an elevated-sensitivity "
    "operating point with mandatory clinician review, not the default "
    "threshold, is the intended deployment mode (Fig. 4).",
    sb=2, sa=2
)
body(
    "We state this plainly rather than let the safety numbers speak "
    "for themselves: these numbers are acceptable only under a "
    "triage/second-reader deployment with mandatory radiologist "
    "review of every case, particularly model-predicted-LGG cases "
    "(Sec. IV-D); they are not strong enough to support independent "
    "diagnosis or treatment planning, and no threshold evaluated "
    "reaches perfect HGG sensitivity. We make no claim that this "
    "model is ready for, or intended for, standalone clinical use, "
    "and we tie this conclusion directly to the external evidence, "
    "not only the internal one: Sec. IV-C2's genuinely external LGG "
    "sensitivity of 7.1% -- far below any internal operating point "
    "this paper reports -- is by itself sufficient grounds for this "
    "conclusion, independent of the internal threshold analysis "
    "above.",
    sa=2, highlight=True
)
body(
    "Age's contribution is plausibly a strong epidemiological prior "
    "(glioblastoma incidence peaks at 55-85; lower grades are more "
    "common in younger adults) rather than a subtle image-independent "
    "signal, letting the model incorporate a well-established clinical "
    "prior pure image classification cannot see. The model's own "
    "attention shows a smaller correct-vs-incorrect Dice gap than "
    "Grad-CAM, consistent with it being conditioned on age alone, not "
    "the predicted class -- age does not change between a correct and "
    "an incorrect prediction for a given subject. Both readings are "
    "correlational interpretations of a single dataset and architecture, "
    "not validated mechanistic claims.",
    sa=2
)
h2("B. Limitations")
blt(
    "External validation shows a real, substantial generalization gap, "
    "not merely an untested risk: Sec. IV-C2's genuine external "
    "evaluation on UCSF-PDGM (different institution, n=495, zero "
    "retraining) shows pooled AUC falling from 0.9058 internally to "
    "0.7843 externally and LGG sensitivity collapsing to 7.1% -- a "
    "far larger drop than the internal leave-site-out proxy (Sec. IV-C) "
    "alone suggested (pooled AUC and LGG sensitivity close to the "
    "random-split figures there). This external cohort is restricted "
    "to 2 of 4 MRI channels, so it does not test the full 4-channel "
    "model directly, and a single external cohort cannot establish how "
    "this gap generalizes to other institutions or scanners. We regard "
    "this as this paper's most important limitation and most important "
    "finding simultaneously.",
    highlight=False,
)
blt(
    "Cross-attention's edge over concatenation is not established at "
    "n=10 -- the point estimate favors "
    "concatenation instead (not significant); the repeated-seed protocol "
    "covers the deployable "
    "seg.-free pipeline (Sec. IV-A, 5 seeds/25 folds) and the oracle-"
    "slice comparison (2 seeds) but not every remaining ablation "
    "variant.",
    highlight=False,
)
for lim in [
    "Molecular markers (IDH, 1p/19q, MGMT, TERT) are absent from every "
    "BraTS 2020 clinical file -- a hard scope limit of this dataset, "
    "not a design choice.",
    "A clinician-in-the-loop evaluation of the workflow in Fig. 4 has "
    "not been performed and is not simulated here; it requires "
    "prospective data collection this project's scope does not include.",
    "GPU latency was not measured, since no CUDA device was available "
    "in this environment; only CPU numbers are reported.",
    "The cohort is glioma-only; a positive prediction is interpretable "
    "only conditional on the case already being a glioma, not as a "
    "general intracranial-pathology screen.",
    "10-epoch training budget: mean validation AUC (per-epoch logs, "
    "deployable configuration) is essentially flat from epoch 6 onward "
    "(BrainFusionLiteV2: 0.916-0.928; image-only: 0.840-0.859 across "
    "epochs 6-10), supporting 10 epochs as converged rather than "
    "cut-short for this configuration; convergence was not re-verified "
    "for every ablation variant individually.",
    "Seed ensembling and hyperparameter tuning (Sec. IV-A2, Table IV-C) "
    "improve pooled AUC to 0.9202 (untuned) and 0.9292 (tuned), both "
    "leakage-free, over the single-model 0.8978, but the tuned "
    "ensemble's gain trades LGG sensitivity down to 0.724 from 0.816 -- "
    "reported as an open trade-off, not resolved, since recalibration "
    "(Table VIII) was fit only against the single-model configuration.",
]:
    blt(lim)
blt(
    "Explainability overlap (Dice 0.11-0.15) supports only coarse "
    "localization, not mechanistic interpretation; the controlled "
    "channel-ablation study (Table XI-B) is now replicated across "
    "all 5 seeds, confirming T1ce as the one modality this model "
    "cannot substitute for (Holm-Bonferroni-significant), but Dice "
    "overlap and occlusion attribution themselves remain single-model "
    "and are not claimed as mechanistic or radiological evidence.",
    highlight=False,
)
blt(
    "Calibration is internally validated only: pooled ECE improves "
    "with isotonic recalibration (Table VII), but broken down by "
    "site/vintage group (Table VIII-B) the two groups with genuine "
    "LGG diversity remain markedly worse-calibrated (ECE 0.1925, "
    "0.1375 vs. 0.0713 pooled) even after recalibration, and this "
    "paper's calibrator has never been refit or evaluated on a "
    "genuinely external cohort -- the favorable external ECE in Sec. "
    "IV-C2 should not be read as evidence of calibration transfer, "
    "given that cohort's severe class imbalance and near-total LGG "
    "failure there.",
    highlight=False,
)
blt(
    "The segmentation-free slice-selection heuristic (Sec. III-B) is a "
    "practical compromise, not a guarantee of tumor-informative slice "
    "selection: choosing the largest-brain-tissue-footprint slice can "
    "plausibly fail for small, peripheral, multifocal, infiltrative, "
    "or otherwise subtle lesions, and 2D slice-level representation "
    "more broadly discards volumetric context. A trained 3-slice "
    "extension (Sec. IV-A3) partly addresses this (+1.05 AUC points "
    "alone, p=0.076; larger once ensembled) but remains a small, fixed "
    "neighborhood, not true volumetric modeling, since diagnostically "
    "important enhancement, necrosis, edema, or infiltrative margins "
    "may still lie outside the selected window; learned "
    "segmentation-free localization, a full 3D backbone, or "
    "MIL-style multi-instance aggregation remain future work.",
    highlight=False,
)
blt(
    "The trained multi-slice extension (Sec. IV-A3) reaches this paper's "
    "highest pooled AUC (0.9331, ensembled) without the sensitivity "
    "trade-off seen in hyperparameter tuning, but a paired bootstrap "
    "shows it is not statistically distinguishable from either "
    "single-slice ensemble (p=0.167, p=0.747); its single-model gain "
    "(p=0.076) also does not cross conventional significance, and it "
    "uses 3x the slices per subject. We describe 0.9331 as this paper's "
    "best point estimate or an exploratory multi-slice result, not a "
    "proven improvement.",
    highlight=False,
)
h2("C. A Positive Engineering Finding: Context Over Fusion Complexity")
body(
    "We say this plainly, to remove any remaining impression that "
    "cross-attention is this paper's main contribution: "
    "BrainFusionLiteV2 is a case-study implementation of the proposed "
    "framework, and the evidence in this paper does not show "
    "cross-attention superiority over simpler concatenation or FiLM "
    "conditioning, under either the oracle-slice (Table III) or the "
    "deployable segmentation-free protocol.",
    sb=1, sa=2, highlight=True
)
body(
    "Simpler fusion achieved statistically equivalent performance to "
    "cross-attention (Sec. IV-A: -0.0115 AUC, p=0.081, n=10), "
    "suggesting that under the proposed deployment framework, richer "
    "input context contributes more to trustworthy grading than "
    "increasingly sophisticated fusion mechanisms -- a positive "
    "engineering finding, not a limitation to explain away: none of "
    "the five evaluation "
    "conditions argued for in Sec. I depend on cross-attention "
    "specifically. Table III's seg.-free columns confirm this holds "
    "under the actual deployable protocol too, if anything more "
    "strongly than under oracle slices. Sec. IV-A3's multi-slice check reinforces this "
    "from the other direction: giving the model more genuine input "
    "(more slices) produced a real, if modest, gain, while making its "
    "fusion operator more sophisticated did not -- richer context, not "
    "fusion complexity, is what moved the needle. Cross-attention is "
    "nonetheless retained for reasons that claim no accuracy edge: it "
    "gives an inspectable, structured modality-interaction mechanism "
    "(its genuine 49-way softmax is a second explainability source, "
    "Sec. IV-G) at a small, quantified cost (10.0% of parameters, Table "
    "I), and it is a documented case study independent of "
    "whether it wins on this benchmark. The primary contribution of "
    "this work is the deployment-oriented framework. BrainFusionLiteV2 "
    "provides the lightweight architectural realization of that "
    "framework, demonstrating how its design principles can be "
    "implemented efficiently while enabling the evaluation protocol "
    "proposed in this study. "
    "The trained multi-slice extension (Sec. IV-A3) is additional "
    "evidence for that same position, not a competing one: applying "
    "the framework a second time shows giving the model more genuine "
    "input helped where making its fusion operator more sophisticated "
    "did not -- a distinction the framework itself is what let us "
    "establish, and why we report the multi-slice result as a "
    "demonstration of its reach rather than a second contribution.",
    sb=2, sa=2, highlight=False
)

# ===========================================================================
# VI. CONCLUSION
# ===========================================================================
h1("VI. Conclusion")
body(
    [
        (
            "This paper presents a deployment-oriented evaluation framework for "
            "trustworthy multimodal glioma grading. ", False
        ),
        (
            "Of the several AUC values this paper reports, only one is "
            "primary: pooled AUC=0.8978±0.0454 for the single-model, "
            "segmentation-free deployable configuration (Table II-B); every "
            "other number below -- ensemble, site-stratified, "
            "leave-site-out, multi-slice, or external -- is explicitly "
            "secondary, a stress test, or exploratory, not a competing "
            "headline. ", False
        ),
        (
            "BrainFusionLiteV2 provides "
            "the lightweight architectural realization of that framework -- "
            "including its multi-slice extension -- and demonstrates, through "
            "the findings below, that trustworthy deployment depends as much on "
            "evaluation methodology as on architectural design. ", False
        ),
        (
            "Five conditions matter: leakage (both the "
            "retrospective-metadata leak this paper excludes by design and the "
            "age-imputation channel documented in Sec. IV-A), oracle "
            "preprocessing, patient-level multi-seed validation, "
            "site confounding, and calibration. None of these five is specific "
            "to cross-attention fusion, and BrainFusionLiteV2 is a "
            "case-study implementation of them, not a claimed "
            "architectural advance: the evidence does not show "
            "cross-attention superiority over simpler concatenation or "
            "FiLM conditioning. ", True
        ),
        (
            "BrainFusionLiteV2 "
            "reaches pooled AUC=0.8978±0.0454 across 5 seeds (25 folds), "
            "still ahead "
            "of image-only but nominally behind simple concatenation "
            "(not statistically significant). A "
            "site-stratified stress test quantifies, rather than only flags, a "
            "structural grade-site confound: a trivial site-identity classifier "
            "reaches 97.0% accuracy on this cohort, exceeding the trained "
            "model's own ~84%. ", False
        ),
        (
            "This confound is structural rather than incidental to this "
            "paper's model: BraTS 2020 as distributed is not safely usable "
            "for unconstrained HGG/LGG benchmarking -- by this paper's "
            "model or any other -- unless site or source effects are "
            "explicitly controlled for. ", False
        ),
        (
            "A genuine leave-site-out retraining -- "
            "responding directly to peer review -- shows a mixed, not "
            "fully reassuring, picture: pooled AUC (0.853) and LGG "
            "sensitivity (82.9%) track the random-split figures closely, "
            "but two of the four held-out groups are one-class or "
            "near-one-class and cannot themselves demonstrate "
            "site-invariant discrimination, and the one large, "
            "grade-diverse held-out group that can (TCIA) shows a real "
            "weakness (reduced HGG sensitivity) rather than "
            "confirmation -- partial robustness at the interpretable "
            "sites, not proof of site-invariance, and not a substitute "
            "for genuine external validation. ", False
        ),
        (
            "Most importantly, genuine external validation matters: it "
            "changes the conclusion internal testing alone would support. "
            "We state plainly and centrally, not only in a limitations "
            "note: the full four-channel deployable model (0.8978, our "
            "primary result) remains internally validated only, since "
            "UCSF-PDGM does not distribute the channels needed to "
            "evaluate it directly. Evaluated with zero retraining on "
            "UCSF-PDGM, a different institution's cohort (n=495), a "
            "matched two-channel control -- internally consistent with "
            "the four-channel model (0.9058 vs. 0.8978) -- shows pooled "
            "AUC falling from 0.9058 internally to 0.7843 externally, "
            "and LGG sensitivity collapses to "
            "7.1% -- a materially larger gap than the internal leave-site-out "
            "proxy alone revealed. ", True
        ),
        (
            "As a further demonstration that this rigor "
            "generalizes, not "
            "a second contribution of equal standing, we point it at a "
            "different architectural question -- does more genuine input (a "
            "multi-slice window) help, fusion mechanism held fixed. ", False
        ),
        (
            "We describe the result as an exploratory best point "
            "estimate, not a proven improvement: a trained multi-slice "
            "extension reaches this paper's best point "
            "estimate once ensembled (AUC=0.9331, LGG sensitivity 0.842), "
            "but neither its single-model gain (p=0.076) nor its lead over "
            "the other ensembles (paired bootstrap p=0.167/0.747) is "
            "statistically significant over single-slice ensembles. ", False
        ),
        (
            "We report this mixed picture plainly and "
            "position BrainFusionLiteV2 as triage/"
            "second-reader decision support requiring mandatory clinician "
            "review, not as an autonomous diagnostic tool.", False
        ),
    ],
    sb=2
)

unnumbered_heading("Acknowledgment")
body("The authors thank the BraTS 2020 challenge organizers for the publicly available dataset.", indent=False, sa=2)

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
    "Q. Chen, L. Wang, Z. Deng, et al., \"Cooperative multi-task learning and interpretable image biomarkers for glioma grading and molecular subtyping,\" Medical Image Analysis, 2025.",
    "Y. Shi, W. Jiang, L. Zhou, et al., \"Radiomics-based ML for glioma grade classification: a multicenter study with SHAP interpretability,\" Transl. Cancer Res., 14(10), 2025.",
    "D. Xu, X. Wang, J. Cai, P.-A. Heng, \"Cross-modality Guidance-aided Multi-modal Learning with Dual Attention for MRI Brain Tumor Grading,\" arXiv:2401.09029, 2024.",
    "\"A Lightweight Multimodal Xception Network for Glioma Grading Using MRI Images,\" Int. J. Imaging Syst. Technol., Wiley, 2024.",
    "\"GliomaCNN: An Effective Lightweight CNN Model...Using Explainable AI,\" Comput. Model. Eng. Sci. (CMES), 140(3), 2024.",
    "E. Calabrese et al., \"The UCSF Preoperative Diffuse Glioma MRI Dataset (UCSF-PDGM),\" Radiology: Artificial Intelligence, 4(6), 2022. Accessed via Kaggle mirror usmansadiqcs/ucsf-pdgm-v3-dataset.",
])

doc.save("BrainFusionLite_ICCE2026.docx")
print("Saved -> BrainFusionLite_ICCE2026.docx")
