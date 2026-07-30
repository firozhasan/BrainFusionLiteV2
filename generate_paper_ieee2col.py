"""
generate_paper_ieee2col.py -- BrainFusionLite_Paper.docx (full main text +
Appendix A) reformatted into genuine IEEE two-column layout.

This is a REFORMAT, not a rewrite: every txt()/tbl()/fig()/eq()/blt() call
below this header is copied verbatim from generate_docx.py, so every word,
table, and figure from the full paper is preserved exactly. Only the
helper-function bodies above the content (page setup, fonts, table/figure
caption placement) were changed, to render that same content in IEEE
two-column style: Times New Roman 10pt body text, a single-column title
block followed by a continuous section break into two columns, table
captions above tables in "TABLE I. ..." style, figure captions below in
"Fig. 1. ..." style, and centered small-caps section headings.

No page-limit target: the full paper (main text + Appendix A, ~8,300
words, 19 tables, 5 figures) is reformatted as-is. At this length it will
run well past a typical 6-8 page conference limit -- expected, since
nothing was cut. Verify final pagination in Word; no renderer is
available in this environment.
"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pathlib import Path
import re

FIG = Path("./brats2020/paper_figures")
doc = Document()

# ---------------------------------------------------------------------------
# Page setup: IEEE two-column geometry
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
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.line_spacing = 1.0

# ── Helpers (IEEE two-column styling; call signatures unchanged from the
# single-column version so every content call below still works as-is) ──────
def sf(run, name="Times New Roman", size=10, bold=False, italic=False, color=None):
    run.font.name   = name
    run.font.size   = Pt(size)
    run.font.bold   = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)

def txt(text, size=9.5, bold=False, italic=False,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY, sb=0, sa=4, name="Times New Roman"):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = align
    p.paragraph_format.first_line_indent = Inches(0.15) if align == WD_ALIGN_PARAGRAPH.JUSTIFY else None
    p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.space_after  = Pt(sa)
    if text:
        r = p.add_run(text)
        sf(r, name=name, size=size, bold=bold, italic=italic)
    return p

def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); sf(r, size=10, bold=True)
    r.font.small_caps = True
    return p

def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); sf(r, size=9.5, bold=False, italic=True)
    return p

def h3(text):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(2)
    r = p.add_run(text); sf(r, size=9, bold=True, italic=True)
    return p

def eq(text, label=None):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after  = Pt(3)
    s = text if not label else f"{text}   ({label})"
    r = p.add_run(s); sf(r, name="Cambria Math", size=9)
    return p

def cap(text, above=False, table_style=False):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2) if above else Pt(2)
    p.paragraph_format.space_after  = Pt(6) if not above else Pt(2)
    display_text = text
    if table_style:
        m = re.match(r'^(Table\s+[\w-]+)\s*:\s*(.*)$', text, re.IGNORECASE)
        if m:
            display_text = f"{m.group(1).upper()}.  {m.group(2)}"
    r = p.add_run(display_text)
    sf(r, size=8, bold=table_style, italic=not table_style)
    if table_style:
        r.font.small_caps = True
    return p

def shade(row, hex_c):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        shd  = OxmlElement("w:shd")
        shd.set(qn("w:val"),   "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"),  hex_c)
        tcPr.append(shd)

def tbl(headers, rows, caption_text=None, col_widths=None):
    # IEEE convention: table caption goes ABOVE the table.
    if caption_text: cap(caption_text, above=True, table_style=True)
    t = doc.add_table(rows=1+len(rows), cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    hrow = t.rows[0]; shade(hrow, "1F4E79")
    for i, h in enumerate(headers):
        c = hrow.cells[i]; c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h); sf(r, size=6.5, bold=True, color=(255,255,255))
    for ri, rd in enumerate(rows):
        row = t.rows[ri+1]
        if ri % 2 == 0: shade(row, "DEEAF1")
        for ci, val in enumerate(rd):
            c = row.cells[ci]; c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ib = str(val).startswith("**") and str(val).endswith("**")
            r = p.add_run(str(val).strip("**")); sf(r, size=6.5, bold=ib)
    if col_widths:
        for i,w in enumerate(col_widths):
            for row in t.rows: row.cells[i].width = Inches(w)
    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(4)
    return t

def fig(path, width_in=3.3, caption_text=None):
    p = doc.add_paragraph()
    p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    if Path(path).exists():
        p.add_run().add_picture(str(path), width=Inches(min(width_in, 3.3)))
    # IEEE convention: figure caption goes BELOW the figure.
    if caption_text: cap(caption_text, above=False, table_style=False)

def algo_box(title, lines):
    """Render an algorithm as a bordered single-cell table."""
    cap_p = doc.add_paragraph()
    cap_p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.paragraph_format.space_before = Pt(6)
    cap_p.paragraph_format.space_after  = Pt(2)
    r = cap_p.add_run(title); sf(r, size=8.5, bold=True)
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    for li, line in enumerate(lines):
        p2 = cell.paragraphs[0] if li == 0 else cell.add_paragraph()
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after  = Pt(0)
        r2 = p2.add_run(line); sf(r2, name="Courier New", size=7.5)
    doc.add_paragraph()

def blt(text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after  = Pt(1)
    r = p.add_run(text); sf(r, size=9.5)
    return p

# ============================================================================
# TITLE / AUTHOR BLOCK -- single column, spans full page width
# ============================================================================
p = doc.add_paragraph()
p.paragraph_format.alignment    = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(6)
p.paragraph_format.space_after  = Pt(8)
r = p.add_run(
    "BrainFusionLite: A Lightweight Cross-Attention Multimodal Fusion Network "
    "for Brain Tumor Grading Under Leakage-Free, Segmentation-Free Evaluation"
)
sf(r, size=20, bold=False)
txt("[Author Name(s)]",                               size=11, italic=True,  align=WD_ALIGN_PARAGRAPH.CENTER, sb=4, sa=2)
txt("[Department, Institution, City, Country]",       size=10, italic=True,  align=WD_ALIGN_PARAGRAPH.CENTER, sb=0, sa=2)
txt("[email@institution.edu]",                        size=10, italic=True,  align=WD_ALIGN_PARAGRAPH.CENTER, sb=0, sa=2)
txt("IEEE International Conference on Consumer Electronics (ICCE 2026)",
    size=10, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, sb=6, sa=10)

# ============================================================================
# BODY -- continuous section break into two columns from here on. Every
# call below this point is unchanged from generate_docx.py: same content,
# same order, only the helper functions above render it differently.
# ============================================================================
body_sec = doc.add_section(WD_SECTION.CONTINUOUS)
body_sec.left_margin = body_sec.right_margin = Inches(0.625)
body_sec.top_margin = Inches(0.75)
body_sec.bottom_margin = Inches(1.0)
set_columns(body_sec, 2)

h1("Abstract")
txt(
    "High- versus low-grade glioma (HGG/LGG) grading from multi-parametric "
    "MRI determines treatment intensity, but automated grading models in "
    "this literature are frequently evaluated under conditions that do not "
    "hold at deployment: post-treatment clinical metadata, attention "
    "modules whose mechanism does not match their mathematics, and slice "
    "selection guided by expert segmentation unavailable at inference. We "
    "present BrainFusionLite, a lightweight (5.27M-parameter) fusion "
    "network evaluated under conditions that avoid all three: metadata "
    "restricted to patient age, a spatial cross-attention module verified "
    "to compute a genuine multi-token softmax over 49 real image tokens, "
    "and segmentation-free slice selection from raw intensity. On BraTS "
    "2020 (369 subjects, 293 HGG/76 LGG, patient-level 5-fold cross-"
    "validation), this configuration reaches AUC = 0.9365 ± 0.0310, "
    "significantly ahead of an equally-corrected image-only baseline "
    "(p=0.0005). A site-stratified stress test, however, shows that a "
    "trivial classifier using no image information -- only a subject's "
    "site of origin -- already reaches 74.5% accuracy on this cohort, "
    "versus 82.1% for the trained model: a substantial share of any "
    "classifier's achievable accuracy on this benchmark is attributable "
    "to a structural grade-site confound rather than confirmed "
    "pathology signal, a finding we believe is broadly relevant beyond "
    "this specific model. Removing the segmentation oracle separately "
    "costs the image-only baseline 7.2 AUC points but only 1.7 for the "
    "proposed model. Replicated across two seeds under matched budgets, "
    "its advantage over simple concatenation is not statistically robust "
    "(p=0.87), a null result we report rather than a more flattering "
    "single-seed comparison. Full calibration and "
    "decision-curve analysis show an 18.1% HGG miss rate at the default "
    "threshold, and quantitative explainability (Grad-CAM, attention "
    "weights, occlusion attribution) shows coarse but correctness-"
    "correlated localization. We position BrainFusionLite as a triage/"
    "second-reader decision-support aid operated at an elevated-"
    "sensitivity threshold with mandatory clinician review, not an "
    "autonomous diagnostic tool, and report every methodological "
    "correction this evaluation required in Appendix A."
)
txt(
    "Index Terms — brain tumor grading, multimodal fusion, cross-attention, "
    "data leakage, clinical decision support, explainable AI, BraTS.",
    italic=True, sb=4, sa=4
)

# ============================================================================
# I. INTRODUCTION
# ============================================================================
h1("I.  Introduction")
txt(
    "Gliomas account for roughly 80% of malignant primary brain tumors, and "
    "the WHO high-grade/low-grade (HGG/LGG) distinction directly determines "
    "treatment intensity: HGG patients face a median survival of 14-16 "
    "months and require immediate aggressive chemoradiotherapy, while LGG "
    "patients may survive years with less toxic management [1], [2]. "
    "Standard multi-parametric MRI (mp-MRI) protocols acquire four "
    "complementary sequences -- native T1, contrast-enhanced T1 (T1ce), T2, "
    "and FLAIR -- each highlighting different tumor characteristics, but "
    "manual grading from these sequences is time-consuming and suffers "
    "substantial inter-reader variability even among trained "
    "neuroradiologists. Deep learning approaches to automated grading from "
    "mp-MRI and clinical metadata are consequently an active area, "
    "promising faster, more consistent grading.",
    sb=4, sa=4
)
txt(
    "Realizing this promise requires evaluation conditions that actually "
    "hold at deployment, which is what BrainFusionLite is designed "
    "around directly: metadata restricted to age, the one variable in "
    "this dataset genuinely available at the pre-treatment decision "
    "point; a fusion mechanism that lets metadata attend to the image "
    "backbone's real spatial feature grid, so its behavior can be "
    "verified by inspection rather than assumed from its name; and slice "
    "selection from image intensity alone, requiring no annotation step "
    "that would not exist at deployment. Together, these choices aim for "
    "reported accuracy that reflects deployed performance rather than an "
    "artifact of the evaluation protocol, checked with the statistical "
    "rigor -- multi-seed replication, paired significance testing, "
    "calibration analysis -- increasingly expected of clinical AI claims. "
    "A fourth condition turns out to matter just as much and is easy to "
    "miss: Section VI-D shows that a classifier given no image "
    "information at all, only a subject's site of origin within this "
    "dataset, already reaches 74.5% accuracy -- meaning a substantial "
    "share of any model's achievable accuracy on this specific benchmark "
    "reflects how the dataset was assembled rather than pathology the "
    "model has learned to recognize, a confound internal cross-"
    "validation alone cannot detect.",
    sa=4
)
txt(
    "We position BrainFusionLite accordingly. The paper's central claim "
    "is not that cross-attention fusion is the right architecture for "
    "this task; it is that five specific conditions -- leakage, oracle "
    "preprocessing, patient-level multi-seed validation, site "
    "confounding, and calibration -- must jointly hold before a "
    "multimodal glioma-grading result can be trusted, and that each "
    "materially changes the reported numbers when enforced (Sections "
    "III-VII). BrainFusionLite is the case study through which this is "
    "made concrete and quantified, not the paper's point in itself: "
    "none of the five findings above is specific to cross-attention "
    "fusion, and each would apply to essentially any multimodal "
    "architecture evaluated on this benchmark under the same "
    "conditions.",
    sa=4
)
txt("This paper's contributions are:", sa=2)
for item in [
    "A leakage-free metadata protocol restricted to patient age -- the only "
    "variable in BraTS 2020 genuinely available at the pre-treatment "
    "grading decision point -- quantified against a non-deployable "
    "retrospective upper bound that includes post-treatment variables.",
    "Statistically rigorous, equal-training-budget, two-seed evaluation "
    "with paired t-test and Wilcoxon signed-rank corroboration and "
    "Holm-Bonferroni correction across comparison families (Section V-C), "
    "showing that fusion-mechanism choice contributes far less than "
    "metadata inclusion itself, and that cross-attention's advantage over "
    "plain concatenation is not reproducible at this sample size -- an "
    "honest null result, not the headline claim.",
    "Segmentation-free slice selection from raw image intensity, with a "
    "quantified accuracy cost relative to expert-mask-guided selection "
    "(Section VI-B) that is substantial for an image-only baseline but "
    "largely absorbed by the metadata-fused model.",
    "A corrected spatial cross-attention module (Section IV-D), verified "
    "by direct inspection to compute a genuine 49-way softmax in place of "
    "an earlier degenerate single-token design (Appendix A) -- the "
    "architectural case study above, included as a validity fix rather "
    "than a claim that this specific mechanism drives the model's "
    "accuracy.",
    "A site-stratified stress test using BraTS's own subject provenance "
    "that reveals a structural grade-site confound and a quantified bound "
    "on how much of the model's accuracy it could mechanically explain "
    "(Section VI-D) -- a finding that extends beyond this model to any "
    "classifier trained on BraTS 2020 as distributed.",
    "Full clinical safety analysis -- calibration, decision-curve analysis, "
    "and threshold operating points -- with an explicit triage/"
    "second-reader deployment recommendation (Section VI-E) rather than an "
    "autonomous-diagnosis framing.",
    "Quantitative, failure-mode-inclusive explainability combining "
    "Grad-CAM, the model's own attention weights, and per-modality "
    "occlusion attribution against ground-truth tumor masks across all "
    "369 subjects (Section VI-F).",
]:
    blt(item)
txt(
    "Every methodological correction this evaluation required -- and the "
    "earlier, less rigorous numbers each correction replaces -- is "
    "reported transparently in Appendix A rather than woven through the "
    "main text, so that the body of this paper describes the final method "
    "directly. The remainder of this paper is organized as follows. "
    "Section II reviews related work. Section III details the dataset and "
    "preprocessing. Section IV presents the fusion network evaluated. "
    "Section V describes the experimental setup and statistical "
    "methodology. Section VI reports results. Section VII discusses "
    "clinical significance and limitations, and Section VIII concludes.",
    sb=4, sa=4
)

# ============================================================================
# II. RELATED WORK
# ============================================================================
h1("II.  Related Work")
h2("A.  CNN- and Transformer-Based Glioma Classification")
txt(
    "Early CNN approaches adapted standard architectures to single- or "
    "multi-class MRI tumor classification, reaching 95-99% accuracy on "
    "single-institution or single-modality datasets under a variety of "
    "validation protocols [3], [4]. Capsule networks were proposed to "
    "better preserve spatial hierarchies than max-pooling CNNs [5], and "
    "GAN-based pretraining has been explored to offset limited annotated "
    "data [6]. Vision Transformers [7] match or exceed CNNs given "
    "sufficient data, but require substantially more samples to learn "
    "spatial priors from scratch; fine-tuning on datasets the size of "
    "BraTS (369 subjects) often destabilizes training, a finding this "
    "paper confirms experimentally (a ViT-Small baseline reaches only "
    "0.819 mean AUC with high fold-to-fold variance, versus 0.941 for a "
    "comparably sized CNN under identical conditions -- Section VI-A). "
    "EfficientNet [8], via compound depth/width/resolution scaling, "
    "offers a strong accuracy-per-parameter trade-off among common "
    "backbones and is the image branch adopted here."
)
h2("B.  Multimodal Fusion and Cross-Attention")
txt(
    "Multimodal fusion of imaging with clinical or genomic data has "
    "improved prognosis and grading in several studies [9]-[11], "
    "typically via concatenation or attention-based fusion; a systematic "
    "review of imaging-EHR fusion found attention-based and late fusion "
    "tend to outperform early concatenation when modalities have "
    "heterogeneous feature distributions [10]. Deep multimodal fusion of "
    "imaging, genomic, and clinical variables improves pan-cancer "
    "prognosis prediction over unimodal models [9], and cross-attention "
    "specifically has been used for genomic-guided pathology feature "
    "refinement [12] and cross-modal segmentation fusion [13], following "
    "the Transformer scaled dot-product attention formulation [14]. None "
    "of these works derives or verifies the softmax behavior of its "
    "attention module under the token counts actually used in its "
    "reported experiments; Appendix A documents a case, encountered "
    "during this paper's own development, where a common simplified "
    "instantiation of cross-attention -- single-token query and "
    "single-token key/value -- is mathematically not attention at all, a "
    "distinction we did not find interrogated elsewhere in this "
    "literature."
)
h2("C.  Class Imbalance, Explainability, and Reported Performance")
txt(
    "The natural HGG:LGG prevalence ratio in clinical cohorts, and in "
    "BraTS 2020 specifically (3.85:1), biases naively trained models "
    "toward the majority class, degrading sensitivity for LGG -- the "
    "class where early, accurate detection most changes management. "
    "Class imbalance is commonly handled via batch-level oversampling, "
    "loss re-weighting, or both; this paper adopts combined sampler- and "
    "loss-level re-weighting (Section IV-F)."
)
txt(
    "Grad-CAM [15] is the standard explainability tool for CNN-based "
    "medical classifiers, but is frequently reported qualitatively in "
    "this literature -- a handful of representative, often exclusively "
    "correctly-classified examples, without quantitative agreement "
    "against expert annotations or any analysis of failure cases. A 2023 "
    "systematic review and meta-analysis of deep-learning HGG/LGG "
    "classification studies found pooled sensitivity 94% (95% CI "
    "91-95%), specificity 93% (91-95%), and AUC 0.98 (0.96-0.99) across "
    "the included literature [16] -- figures well above the leakage-free, "
    "oracle-free result reported in Section VI-A here, consistent with "
    "the review's own observation that included studies frequently lack "
    "a common validation protocol and external validation. We are not "
    "aware of prior glioma-grading work that quantifies Grad-CAM/tumor-"
    "mask overlap via Dice across a full cohort, contrasts correct "
    "against incorrect predictions, or reports per-modality occlusion "
    "attribution -- all three of which are provided in Section VI-F, "
    "alongside the model's own attention weights as a second, "
    "non-gradient-based explanation source."
)

# ============================================================================
# III. DATASET AND PREPROCESSING
# ============================================================================
h1("III.  Dataset and Preprocessing")
h2("A.  BraTS 2020 Dataset")
txt(
    "We use the BraTS 2020 training collection: 369 subjects (293 HGG, "
    "79.4%; 76 LGG, 20.6%), each with four co-registered, skull-stripped "
    "MRI sequences (FLAIR, T1, T1ce, T2) at 240x240 per slice, resized to "
    "224x224 via bilinear interpolation for the image branch [17], [18]. "
    "The companion clinical file additionally provides age, survival "
    "days, and extent of resection (EoR) for a subset of subjects."
)
h2("B.  Leakage-Free Metadata")
txt(
    "Survival duration and EoR are observed only after treatment -- "
    "survival accrues from diagnosis onward and EoR is a surgical "
    "outcome -- so neither is available at the intended pre-treatment "
    "grading decision point, and both are substantially incomplete "
    "(36.0% and 50.4% missing respectively). We therefore use only "
    "min-max-normalized age, Age_norm = (Age - Age_min)/(Age_max - "
    "Age_min), as clinical metadata throughout the main text. A "
    "retrospective 6-feature vector including survival, EoR, and a "
    "missingness flag is reported once, in Section VI-A, solely as a "
    "non-deployable upper-bound reference."
)
tbl(
    ["Feature", "Range", "Missing %", "Available pre-treatment?"],
    [
        ["Age_norm (used)", "[0,1]", "0%", "Yes"],
        ["Survival_days (reference only)", "[-1,4000]", "36.0%", "No -- accrues post-diagnosis"],
        ["Extent of resection (reference only)", "{GTR,STR,NA}", "50.4%", "No -- surgical outcome"],
    ],
    caption_text="Table I: Clinical metadata features and pre-treatment availability."
)
h2("C.  Segmentation-Free Slice Selection")
txt(
    "Each subject is represented by a single axial slice, selected "
    "without reference to the expert tumor segmentation mask: "
    "s* = argmax_k sum_m ||I_m(:,:,k) > tau||_1 (tau=0.01), the slice "
    "with the largest brain-tissue footprint summed over the four "
    "modalities I_m, computed from raw intensities alone. This is a "
    "genuinely deployable rule -- it requires no annotation step "
    "unavailable at inference time. Section VI-B reports its accuracy "
    "cost relative to an expert-mask-guided oracle, evaluated as a "
    "reference baseline."
)
h2("D.  Image Preprocessing Pipeline")
txt(
    "The selected slice's four modalities are stacked as input channels "
    "(rather than processed by separate per-modality encoders), each "
    "independently intensity-normalized, giving a single 4-channel "
    "224x224 tensor per subject. Splits are stratified by grade at the "
    "subject level (Section V-A); because each subject contributes "
    "exactly one slice, no subject-level leakage across the train/"
    "validation boundary is possible within a fold."
)
h2("E.  Site Provenance and the Grade-Site Confound")
txt(
    "BraTS subject IDs encode originating collection/site: 88 subjects "
    "from CBICA (University of Pennsylvania, 100% HGG), 167 re-"
    "distributed via The Cancer Imaging Archive (TCIA, 102 HGG/65 LGG, "
    "pooling the TCGA-GBM and TCGA-LGG collections), and 30 from the "
    "original BraTS 2013 cohort (20 HGG/10 LGG, multi-institution). The "
    "167 TCIA-sourced subjects carry a further identifier whose middle "
    "field is a TCGA tissue-source-site code for a specific contributing "
    "hospital; extracting it shows that all 11 of 11 (100%) distinct "
    "tissue-source-sites represented are grade-pure -- 7 entirely HGG, 4 "
    "entirely LGG, zero mixed. Grade is therefore not merely correlated "
    "with contributing site within this subset, it is perfectly "
    "collinear with it: any systematic acquisition difference between "
    "the TCGA-GBM and TCGA-LGG collections (scanner vendor, field "
    "strength, contrast protocol) is available to a deep network as a "
    "shortcut for predicting grade, indistinguishable in principle from "
    "genuine pathological signal using this dataset alone. This is an "
    "artifact of how the two source collections were separately "
    "assembled, not a property of tumor biology. Section VI-D uses this "
    "provenance for a site-stratified stress test and a quantified bound "
    "on how much of this paper's accuracy the confound could mechanically "
    "explain; Section VII-C discusses its implications for external "
    "validity."
)
tbl(
    ["Site", "n", "HGG", "LGG", "Provenance"],
    [
        ["CBICA", "88", "88", "0", "University of Pennsylvania"],
        ["TCIA", "167", "102", "65", "TCGA-GBM + TCGA-LGG collections (11 sites, all grade-pure)"],
        ["2013", "30", "20", "10", "Original BraTS 2013 cohort, multi-institution"],
    ],
    caption_text="Table II: BraTS 2020 subject provenance by originating collection/site."
)

# ============================================================================
# IV. METHODOLOGY: BRAINFUSIONLITE
# ============================================================================
h1("IV.  Proposed Methodology: BrainFusionLite")
h2("A.  Architecture Overview")
txt(
    "BrainFusionLite follows a four-stage pipeline: an image branch "
    "producing both a pooled feature and a set of spatial tokens, a "
    "metadata branch encoding age, a spatial cross-attention fusion "
    "module, and a classifier head. Figure 1 shows the complete "
    "architecture."
)
fig(FIG / "fig_ieee_architecture.png", width_in=5.2,
    caption_text="Fig. 1. BrainFusionLite architecture: metadata (1 token) queries 49 "
                 "real spatial image tokens via multi-head cross-attention, producing a "
                 "genuine per-head softmax over 49 keys.")
h2("B.  Image Branch: EfficientNet-B0 with Four-Channel Adaptation")
txt(
    "The image branch is EfficientNet-B0 pretrained on ImageNet, adapted "
    "to 4-channel input by tiling/averaging the RGB stem weights across "
    "the fourth channel so all four MRI modalities receive gradient from "
    "epoch one. We take the pre-pooling feature map F in R^{1280x7x7} "
    "and derive two representations from it: a pooled feature v_img in "
    "R^{256} (linear projection of the global-average-pooled vector) and "
    "a spatial token sequence T_img in R^{49x256} (one 256-d token per "
    "spatial location, projected per-token from the 1280-d channel "
    "vector). The token sequence is what makes the cross-attention module "
    "below a genuine multi-key attention operation rather than a "
    "single-vector transform."
)
h2("C.  Metadata Branch")
txt(
    "Age is encoded by a 3-layer BatchNorm MLP, 1->64->128->256, into "
    "f_meta in R^{256} (Eq. 1)."
)
eq("f_meta = W3*ReLU(BN2(W2*ReLU(BN1(W1*Age_norm+b1))+b2))+b3", "1")
h2("D.  Spatial Cross-Attention Fusion")
txt(
    "Metadata queries the 49 spatial image tokens: Q=f_meta (1 token), "
    "K=V=T_img (49 tokens). Multi-head attention (h=4 heads, d_k=64) "
    "computes, per head i:"
)
eq("head_i = softmax(Q*Wi^Q (K*Wi^K)^T / sqrt(64)) * V*Wi^V,  i=1..4", "2")
txt(
    "Because K and V contain 49 real, spatially distinct tokens, this "
    "softmax is a genuine 49-way distribution per head -- verified by "
    "direct inspection of the trained model's attention weights, which "
    "sum to 1.0 across 49 keys with non-uniform values (contrast with "
    "Appendix A-4). The four heads are concatenated "
    "and projected to A in R^{256}, combined with f_meta by a residual "
    "connection and LayerNorm, then a feed-forward sublayer (Eq. 3), "
    "giving f_attn, which is fused with the pooled image feature (Eq. 4)."
)
eq("z1 = LN(f_meta + Drop(A));  f_attn = LN(z1 + Drop(FFN(z1)))", "3")
eq("f_fused = LayerNorm(v_img + f_attn)", "4")
h2("E.  Classifier Head")
txt(
    "f_fused is passed through a 2-layer MLP (256->128->2, dropout 0.3) "
    "to produce class logits for HGG/LGG."
)
h2("F.  Training Objective: Class-Imbalance-Aware Loss")
txt(
    "With 293 HGG vs. 76 LGG (3.85:1), we combine batch-level resampling "
    "with loss re-weighting. A WeightedRandomSampler draws each sample "
    "with probability proportional to the inverse size of its class, and "
    "cross-entropy is separately scaled by normalized inverse-frequency "
    "class weights (Eq. 5), giving w_LGG ~ 0.794 and w_HGG ~ 0.206 -- LGG "
    "errors penalized 3.85x more than HGG errors during optimization."
)
eq("w_c = (1/N_c) / sum_k(1/N_k),   L = -sum_c w_c * y_c * log(p_hat_c)", "5")
h2("G.  Complexity and Parameter Analysis")
tbl(
    ["Module", "Parameters", "% of total"],
    [
        ["EfficientNet-B0 backbone", "4,007,836", "76.1%"],
        ["Spatial token + pool projection", "656,384", "12.5%"],
        ["Metadata MLP", "41,856", "0.8%"],
        ["Cross-attention (4 heads) + FFN", "527,104", "10.0%"],
        ["Classifier head", "33,154", "0.6%"],
        ["**Total**", "**5,266,846**", "**100%**"],
    ],
    caption_text="Table III: Parameter breakdown, BrainFusionLite."
)
h2("H.  Computational Efficiency")
txt(
    "Parameter count alone does not demonstrate that a model is "
    "lightweight in practice, so Table III-b reports measured compute "
    "cost rather than parameters only: FLOPs per forward pass, on-disk "
    "checkpoint size, and CPU inference latency, all measured directly "
    "on the commodity hardware used throughout this paper's development "
    "(4-thread consumer-grade Intel CPU; no CUDA-capable GPU was "
    "available in this environment, stated explicitly rather than "
    "silently omitted or estimated)."
)
tbl(
    ["Metric", "Value"],
    [
        ["FLOPs (batch=1, 224x224x4 input)", "0.405 GFLOPs"],
        ["On-disk checkpoint size (state_dict)", "20.4 MB"],
        ["CPU latency, batch=1 (4 threads)", "85.2 +/- 13.9 ms/sample"],
        ["CPU latency, batch=1 (1 thread)", "118.8 +/- 12.0 ms/sample"],
        ["CPU latency, batch=8 (4 threads)", "402.6 +/- 34.4 ms/batch (~50.3 ms/sample)"],
    ],
    caption_text="Table III-b: Measured computational cost (CPU, this paper's "
                 "development hardware; 50 timed runs after 10 warmup iterations)."
)
txt(
    "At sub-second per-sample latency on a 4-thread laptop-class CPU with "
    "no batching and no GPU, BrainFusionLiteV2 is practical for the "
    "single-case, non-real-time triage workflow of Figure 3 -- inference "
    "is not the bottleneck in a workflow where a radiologist review step "
    "already follows. We did not measure GPU latency, since none was "
    "available in this environment; a modern GPU would be expected to "
    "reduce these numbers substantially, but we report only what was "
    "directly measured rather than an extrapolated figure. The 0.405 "
    "GFLOPs figure is consistent with EfficientNet-B0's known "
    "efficiency-per-parameter profile (Section II-A) and confirms the "
    "cross-attention and metadata branches (Table III, 23.9% of "
    "parameters combined) add comparatively little compute overhead to "
    "the image backbone."
)

# ============================================================================
# V. EXPERIMENTAL SETUP
# ============================================================================
h1("V.  Experimental Setup")
h2("A.  Implementation Details and Evaluation Protocol")
txt(
    "All models are trained with AdamW [19] (lr=3e-4, weight decay=1e-4), "
    "CosineAnnealingLR (T_max = epochs), batch size 8, 10 epochs, under "
    "patient-level StratifiedKFold (k=5, seed=42), so every subject "
    "appears in exactly one validation fold. A second, independent "
    "StratifiedKFold split (seed=123) is used for the repeated-seed "
    "robustness check in Section VI-C. Every comparison in this paper "
    "uses identical epoch budgets across all compared models; Appendix "
    "A-5 documents an earlier, unequal-epoch ablation whose results are "
    "superseded by the equal-budget comparisons reported here, and "
    "Appendix A-7 checks directly, from recorded per-epoch validation "
    "metrics, that 10 epochs is a converged rather than a cut-short "
    "budget for the paper's deployable configuration."
)
tbl(
    ["Hyperparameter", "Value"],
    [
        ["Optimizer", "AdamW [19]"],
        ["Learning rate / weight decay", "3e-4 / 1e-4"],
        ["LR schedule", "CosineAnnealingLR"],
        ["Batch size / epochs", "8 / 10"],
        ["Embedding dim. / attention heads", "256 / 4"],
        ["Dropout (proj. / meta / classifier)", "0.3 / 0.2 / 0.3"],
        ["CV protocol", "Patient-level StratifiedKFold, k=5"],
        ["Seeds", "42 (primary), 123 (replication, Section VI-C)"],
    ],
    caption_text="Table IV: Hyperparameter configuration, all models."
)
h2("B.  Baseline Fusion Mechanisms")
txt(
    "We compare BrainFusionLite against feature concatenation and FiLM "
    "conditioning, both using the identical image branch and metadata. "
    "Concat Fusion concatenates pooled image and metadata embeddings "
    "before a linear classifier: f_fused = [v_img || f_meta] in "
    "R^{320}. FiLM [20] instead predicts a per-channel scale and shift "
    "from metadata and applies them to the pooled image feature (Eq. 6) "
    "-- a real conditioning mechanism that makes no attention claim, "
    "included as a second, architecturally distinct comparison point."
)
eq("(gamma, beta) = MLP(f_meta);  f_fused = (1+gamma)*v_img + beta", "6")
txt(
    "We also compare against single-modality/architecture baselines "
    "trained under the same protocol: a ResNet-50 image-only model "
    "(T1ce only, the modality most associated with contrast enhancement "
    "in HGG), a 4-modality EfficientNet-B0 image-only model, and a "
    "4-modality ViT-Small [7] image-only model, isolating how much of "
    "BrainFusionLite's performance comes from backbone choice and "
    "modality count rather than metadata fusion."
)
h2("C.  Statistical Methodology")
txt(
    "Every AUC comparison is a two-sided paired test on fold-level AUCs "
    "(paired by fold index, and by seed where both models share the same "
    "seed set), reported with the paired t-test p-value and corroborated "
    "with a non-parametric Wilcoxon signed-rank test on the same paired "
    "differences. At n=5 folds, the Wilcoxon test's minimum achievable "
    "two-sided p-value is 0.0625 (all five differences same sign), so it "
    "cannot independently reach conventional significance (p<0.05) at "
    "this sample size regardless of effect size or consistency -- we "
    "report both tests and are explicit about this floor rather than "
    "letting a single test's threshold-crossing imply more confidence "
    "than the sample size supports. At n=10 (the two-seed pooled "
    "comparisons of Section VI-C), this floor is much lower and Wilcoxon "
    "p-values are directly informative. Confidence intervals reported as "
    "[lo, hi] use the t-distribution with n-1 degrees of freedom around "
    "the pooled-fold mean. Where a family of related comparisons is "
    "drawn from the same experiment, we additionally check conclusions "
    "against Holm-Bonferroni-corrected significance thresholds."
)

# ============================================================================
# VI. RESULTS
# ============================================================================
h1("VI.  Results")
txt(
    "This paper reports one primary number for the deployable, fully "
    "corrected configuration: AUC = 0.9365 +/- 0.0310 for BrainFusionLite "
    "with age-only metadata and segmentation-free slice selection "
    "(Section VI-B, Table VII). Every other AUC in this section is "
    "explicitly labeled as a baseline, an ablation variant, a reference "
    "upper bound, or a comparison point -- not a competing headline "
    "result.",
    italic=True, sb=4, sa=4
)
h2("A.  Core Comparison")
txt(
    "Table V compares fusion mechanisms under age-only metadata and "
    "expert-mask (oracle) slice selection, pooled across seeds 42 and "
    "123 (n=10 folds) at matched 10-epoch training budgets. Oracle "
    "slices are used here specifically to isolate fusion-mechanism "
    "differences from the slice-selection question addressed separately "
    "in Section VI-B; the paper's actual deployable result uses "
    "segmentation-free slices and is reported in Table VII."
)
tbl(
    ["Model", "Metadata", "Seeds", "AUC (95% CI or +/- std)"],
    [
        ["ResNet-50 (T1ce only)", "None", "1", "0.8877 +/- 0.0206"],
        ["ViT-Small (4-mod)", "None", "1", "0.8187 +/- 0.0787"],
        ["EfficientNet-B0 (4-mod, image only)", "None", "1", "0.9412 +/- 0.0264"],
        ["Age-only MLP", "Age", "1", "0.9071 +/- 0.0098"],
        ["Concat Fusion", "Age", "2", "0.9552 [0.9312, 0.9792]"],
        ["FiLM Fusion", "Age", "2", "0.9394 [0.9128, 0.9660]"],
        ["**BrainFusionLite (proposed)**", "**Age**", "**2**", "**0.9563 [0.9413, 0.9714]**"],
        ["All-metadata (retrospective, reference)", "Age+Surv.+EoR", "1", "0.9165 +/- 0.0112 (non-deployable, see Section III-B)"],
    ],
    caption_text="Table V: Core comparison, oracle slices, matched 10-epoch training budget."
)
txt(
    "BrainFusionLite's pooled advantage over Concat Fusion is +0.0012 AUC "
    "(paired t p=0.873, Wilcoxon p=0.846, n=10) and over FiLM is +0.0169 "
    "(t p=0.072, Wilcoxon p=0.068); neither reaches conventional "
    "significance, and both tests agree. Per-seed results disagree on "
    "which of BrainFusionLite/Concat wins (BrainFusionLite ahead at seed "
    "42 by 0.0084, Concat ahead at seed 123 by 0.0061) by a larger margin "
    "than either model's pooled edge over the other. We cannot conclude "
    "that cross-attention reproducibly beats simple concatenation once "
    "training budgets are equalized and seeds replicated, and report this "
    "null result rather than a more flattering single-seed comparison."
)

h2("B.  Cost of Removing the Segmentation Oracle")
txt(
    "Table VI isolates the accuracy cost of replacing expert-mask-guided "
    "slice selection with the segmentation-free heuristic of Section "
    "III-C, single-seed (42), age-only metadata. This is the paper's "
    "deployable configuration: no expert annotation is required at "
    "inference time."
)
tbl(
    ["Model", "Oracle slices", "Seg.-free slices", "Delta AUC (paired t p, Wilcoxon p)"],
    [
        ["Image-only (EfficientNet-B0)", "0.9412", "0.8692", "-0.0720 (p<0.0001, Wilcoxon p=0.0625)"],
        ["**BrainFusionLite (proposed)**", "**0.9530**", "**0.9365**", "**-0.0165 (p=0.073, Wilcoxon p=0.125)**"],
    ],
    caption_text="Table VI: Cost of removing the mask-selection oracle (5-fold CV, seed 42)."
)
txt(
    "The image-only baseline collapses by 7.2 AUC points once oracle "
    "slices are removed; BrainFusionLite drops only 1.7 points and "
    "remains significantly ahead of the equally-corrected image-only "
    "baseline (Delta=+0.0673, paired t p=0.0005, Wilcoxon p=0.0625 -- the "
    "n=5 floor discussed in Section V-C; direction and near-floor p-value "
    "agree with the t-test's conclusion). AUC = 0.9365 +/- 0.0310 is "
    "therefore this paper's single reported result for the proposed, "
    "fully deployable configuration."
)
fig(FIG / "fig_ieee_main_result.png", width_in=4.6,
    caption_text="Fig. 2. Image-only collapses without oracle slices; BrainFusionLite "
                 "(0.9365 +/- 0.0310, segmentation-free) is this paper's deployable "
                 "result and still beats image-only significantly (p=0.0005).")
tbl(
    ["Fold", "1", "2", "3", "4", "5", "Mean +/- Std"],
    [
        ["AUC", "0.890", "0.955", "0.914", "0.978", "0.945", "0.9365 +/- 0.031"],
        ["Accuracy", "0.851", "0.919", "0.878", "0.919", "0.918", "0.897 +/- 0.028"],
    ],
    caption_text="Table VII: Per-fold results, BrainFusionLite (segmentation-free, deployable configuration)."
)
txt(
    "The fold-to-fold spread (0.890-0.978, a 0.088 AUC range) is larger "
    "than the difference between any two fusion mechanisms in Table V, "
    "underscoring why every comparison in this paper is reported with a "
    "confidence interval or paired significance test rather than a "
    "single point estimate."
)

h2("C.  Component Ablation")
txt(
    "Table VIII isolates each component's contribution under matched "
    "10-epoch training, retrospective metadata (for direct comparability "
    "with the metadata-only row), and oracle slices. Metadata inclusion "
    "contributes the largest single gain; the spread among fusion "
    "mechanisms themselves is under 0.003 AUC, far smaller than the "
    "metadata-inclusion gain -- fusion-mechanism choice is a second-order "
    "effect relative to whether clinical metadata is used at all, "
    "consistent with Section VI-A's finding that mechanism choice does "
    "not survive seed replication."
)
tbl(
    ["Variant", "Metadata", "Fusion", "AUC"],
    [
        ["Image only", "No", "--", "0.9412"],
        ["Metadata only", "Retrospective", "--", "0.9165"],
        ["Concatenation", "Retrospective", "Concat", "0.9665"],
        ["Cross-attention (proposed mechanism)", "Retrospective", "Spatial attn.", "0.9692"],
    ],
    caption_text="Table VIII: Component ablation (5-fold CV, matched 10-epoch budget)."
)

h2("D.  Site-Stratified Stress Test and a Quantified Confound Bound")
txt(
    "Internal cross-validation alone cannot rule out a model learning "
    "dataset-specific acquisition patterns rather than genuine pathology. "
    "We stratify the deployable model's pooled out-of-fold predictions "
    "(reconstructed with no retraining, since every subject falls in "
    "exactly one validation fold) by the site provenance identified in "
    "Section III-E."
)
tbl(
    ["Site", "n", "HGG", "LGG", "AUC", "Accuracy"],
    [
        ["2013", "30", "20", "10", "0.7900", "0.7333"],
        ["CBICA", "88", "88", "0", "undefined (1 class)", "0.8864"],
        ["TCIA", "167", "102", "65", "0.8745", "0.7784"],
        ["**Overall (pooled)**", "**369**", "**293**", "**76**", "**0.9056**", "**0.8211**"],
    ],
    caption_text="Table IX: Site-stratified performance, pooled out-of-fold predictions. "
                 "(Pooled AUC differs from the mean-of-fold AUC in Table VII because it ranks "
                 "all 369 subjects together across five separately trained models rather than "
                 "within each fold; both are legitimate, commonly reported quantities.)"
)
txt(
    "Performance is not uniform across sites: the 2013 cohort shows the "
    "weakest discrimination (AUC=0.79); CBICA, entirely HGG, cannot yield "
    "an AUC by definition. Because all 11 TCGA tissue-source-sites within "
    "TCIA are grade-pure (Section III-E), this lets us compute, not only "
    "assert, an upper bound on how much of this accuracy a classifier "
    "with zero pathological signal could reach by memorizing site-to-"
    "grade lookup alone. A trivial baseline predicting the majority grade "
    "of a subject's known site is correct by definition for all 88 CBICA "
    "and all 167 TCIA subjects (255 subjects); for the 30 subjects in the "
    "2013 cohort, which lacks a finer per-institution code, the best this "
    "baseline can do is guess the cohort-level majority (HGG, 20 of 30). "
    "This image-blind classifier therefore reaches 275/369 = 74.5% "
    "accuracy using site identity alone -- only 7.6 points below the "
    "trained model's actual pooled accuracy of 82.1%. That margin is real "
    "evidence the model is not purely exploiting the site shortcut, but "
    "it also means the trivial baseline already accounts for 90.7% of the "
    "model's total correct classifications, so this dataset has limited "
    "power to separate a genuine pathology classifier from a strong "
    "site-shortcut classifier. This bound applies mechanically to any "
    "classifier trained and evaluated on BraTS 2020 as distributed, "
    "including the comparisons in Table XIV, not only to this paper's "
    "model; we are not aware of it appearing elsewhere in this "
    "literature. Section VII-C discusses what would be required to close "
    "it."
)

h2("E.  Clinical Safety and Operating Points")
txt(
    "Figure 3 shows the intended deployment workflow: model output feeds "
    "an elevated-sensitivity operating point, and every case -- "
    "especially model-predicted-LGG cases -- receives mandatory "
    "radiologist review before a treatment decision."
)
fig(FIG / "fig_clinical_workflow.png", width_in=6.0,
    caption_text="Fig. 3. Intended clinical deployment workflow (preprocessing: "
                 "Section III-C; threshold: Section VI-E). The model's role (stages "
                 "3-4) is decision support, not autonomous diagnosis; stages 5-6 are "
                 "human-in-the-loop (Section VII-C).")
txt(
    "At the default 0.5 threshold (pooled out-of-fold predictions), 53 "
    "of 293 HGG subjects (18.1%) are missed and NPV(LGG)=54.3% -- a "
    "'predicted LGG' output is right only slightly more often than "
    "chance. PR-AUC is 0.971 (HGG-positive) and 0.740 (LGG-positive); "
    "ECE=0.140, Brier=0.133."
)
tbl(
    ["", "Predicted LGG", "Predicted HGG", "Recall"],
    [
        ["True LGG (n=76)", "63", "13", "82.9%"],
        ["True HGG (n=293)", "**53**", "240", "81.9%"],
    ],
    caption_text="Table X: Pooled confusion matrix at the default threshold."
)
fig(FIG / "fig12_clinical_safety.png", width_in=5.4,
    caption_text="Fig. 4. Precision-recall (left, dashed lines = no-skill baseline "
                 "at class prevalence), calibration (center, ECE=0.1399, "
                 "Brier=0.1333), and decision-curve (right) analysis. The default "
                 "threshold is neither well-calibrated nor safety-optimal.")
txt("Table XI sweeps the decision threshold for higher HGG sensitivity; no threshold reaches 100%.")
tbl(
    ["Target HGG sens.", "Threshold", "LGG spec.", "PPV(HGG)", "NPV(LGG)"],
    [
        ["90%", "0.173", "73.7%", "93.0%", "65.9%"],
        ["95%", "0.083", "63.2%", "90.9%", "77.4%"],
        ["99%", "0.026", "29.0%", "84.4%", "91.7%"],
    ],
    caption_text="Table XI: Threshold operating points for elevated HGG sensitivity."
)
txt(
    "Given these miss rates and ECE=0.14, BrainFusionLite is not "
    "presented as autonomous: Section VII-A discusses the clinical "
    "asymmetry that motivates operating at an elevated-sensitivity "
    "threshold with mandatory review, per the workflow in Figure 3."
)

h2("F.  Explainability")
txt(
    "We compare three explanation sources against ground-truth tumor "
    "masks (Dice, n=369, out-of-fold): Grad-CAM at two target-layer "
    "resolutions (7x7 and 14x14) and the model's own 49-way spatial "
    "cross-attention weights, reshaped to a 7x7 map -- a complementary, "
    "non-gradient-based explanation produced by the model's actual "
    "forward pass rather than a post-hoc approximation."
)
tbl(
    ["Method", "Overall", "Correct", "Incorrect"],
    [
        ["Grad-CAM 7x7", "0.113", "0.122", "0.067"],
        ["Grad-CAM 14x14", "0.114", "0.125", "0.065"],
        ["Model's own attention", "0.150", "0.151", "0.145"],
    ],
    caption_text="Table XII: Dice overlap, explanation map vs. tumor mask (28/369 "
                 "zero-tumor-pixel subjects excluded as undefined)."
)
txt(
    "Overlap is modest for all three (0.11-0.15) -- coarse hemisphere "
    "localization, not precise delineation -- and meaningfully lower for "
    "misclassified subjects under both Grad-CAM variants; the model's own "
    "attention shows a smaller correct-vs-incorrect gap, consistent with "
    "it being computed from age-conditioned image tokens rather than a "
    "class-discriminative gradient."
)
tbl(
    ["Modality", "Overall", "Correct", "Incorrect"],
    [
        ["FLAIR", "+0.153", "+0.119", "+0.309"],
        ["**T1**", "**+0.229**", "+0.236", "+0.197"],
        ["T1ce", "+0.170", "+0.138", "+0.317"],
        ["T2", "+0.125", "+0.099", "+0.245"],
    ],
    caption_text="Table XIII: Per-modality occlusion attribution [21] (mean drop in "
                 "predicted-class probability when a channel is occluded)."
)
txt(
    "T1 (non-contrast) carries the highest average importance, "
    "unexpectedly outranking T1ce, the modality clinical practice treats "
    "as the primary HGG contrast-enhancement marker; every modality's "
    "importance roughly doubles for misclassified subjects except T1, "
    "suggesting errors are associated with brittle single-channel "
    "reliance rather than robust multimodal integration."
)
fig(FIG / "fig13_explainability_failure_modes.png", width_in=5.6,
    caption_text="Fig. 5. Failure-mode explainability panel: FLAIR+tumor mask, "
                 "Grad-CAM 7x7/14x14, and the model's own attention, for a correct "
                 "HGG, a correct LGG, a missed HGG (false negative), and a "
                 "misclassified LGG (false positive).")
txt(
    "We regard this as a genuine strengthening of the paper's "
    "explainability evidence, not proof of trustworthy localization: "
    "Dice~0.11-0.15 supports only a coarse sanity check, and the "
    "per-modality/failure-mode patterns are correlational, computed once "
    "without a held-out replication of the explainability analysis "
    "itself."
)

h2("G.  Comparison to Recent Literature")
tbl(
    ["Work (year)", "Dataset", "Protocol", "AUC / Accuracy"],
    [
        ["Chen et al. [22] 2025 (Med. Image Anal.)", "Multi-center, 1800+ cases", "not stated in abstract; segmentation-free", "MCC +4.1% vs. baseline (AUC not stated)"],
        ["Shi et al. [23] 2025", "TCGA+UCSF+NTUA, 905 pts, 3 cohorts", "10-fold CV x10, 2 external cohorts", "AUC 0.90 (int.) / 0.83, 0.88 (ext.)"],
        ["Xu et al. [24] 2024", "BraTS18/19", "not stated as patient-level CV", "0.985 / 0.966"],
        ["Wiley Xception [25] 2024", "382 cases", "single train/test split", "Acc 92.7%, AUC 0.941"],
        ["GliomaCNN [26] 2024", "BraTS20", "protocol unconfirmed", "Acc ~99.2%"],
        ["Sun et al. [16] 2023 (meta-analysis, pooled)", "27+ studies, heterogeneous", "systematic review, protocols not harmonized", "AUC 0.98 pooled (CI 0.96-0.99)"],
        ["**Ours (BrainFusionLite)**", "**BraTS20**", "**5-fold patient-level CV, leakage-free, seg.-free**", "**AUC 0.9365 +/- 0.0310**"],
    ],
    caption_text="Table XIV: Comparison to recent literature (six individually verified "
                 "papers plus a broader meta-analytic benchmark)."
)
txt(
    "Our AUC is lower than every individually comparable figure here, "
    "sometimes widely, and below the meta-analytic pooled figure. Shi et "
    "al. [23] is, to our knowledge, the strongest evaluation in this "
    "table: a genuinely external, multi-center, non-BraTS cohort with "
    "molecular markers as metadata, and its externally validated AUC "
    "(0.83-0.88) sits closer to our leakage-free BraTS result than any "
    "BraTS-only comparison does -- exactly the kind of validation "
    "Section VI-D identifies as missing from this paper, and we note "
    "that gap plainly rather than let a same-dataset comparison stand in "
    "for it. Chen et al. [22], published in a top venue for this "
    "specific subfield on a comparably large multi-center cohort, "
    "reports only a relative (MCC) improvement over its own baselines in "
    "the available abstract, not an absolute AUC we could place in this "
    "table's final column; we include it for positioning rather than "
    "direct numeric comparison, and say so rather than substitute an "
    "unconfirmed number. Neither Wiley Xception [25] nor GliomaCNN [26] "
    "is confirmed to use patient-level cross-validation, a known source "
    "of inflation via same-patient leakage across slices; the "
    "meta-analysis [16] itself reports that included studies frequently "
    "lack a common validation protocol and external validation. We read "
    "this table as evidence of where this literature's evaluation "
    "protocols generally stand, not as a claim of superiority: a lower, "
    "protocol-transparent number is, in our view, more useful to a "
    "practitioner deciding whether to trust this class of model than a "
    "higher number of uncertain provenance."
)

# ============================================================================
# VII. DISCUSSION
# ============================================================================
h1("VII.  Discussion")
h2("A.  Clinical Significance")
txt(
    "The two error types in Table X are not clinically symmetric. A "
    "missed HGG (false negative, 53/293 at the default threshold) delays "
    "aggressive chemoradiotherapy for a tumor with median survival "
    "measured in months -- plausibly the more dangerous error; a "
    "false-positive LGG called HGG (13/76) leads to unnecessarily "
    "intensive treatment of a more indolent tumor, a real but generally "
    "less acute harm. This asymmetry is why Section VI-E reports "
    "elevated-sensitivity operating points rather than the default "
    "threshold alone: a deployment tuned for 95% HGG sensitivity "
    "(threshold 0.083) trades LGG specificity down to 63.2% but caps the "
    "more dangerous error at 5% of HGG cases, a trade a supervising "
    "clinician -- not the model in isolation -- should be able to make "
    "explicitly, following the workflow in Figure 3, rather than inherit "
    "silently from a default threshold chosen for overall accuracy."
)
txt(
    "Closing the gap identified in Section VI-D -- between the model's "
    "82.1% pooled accuracy and the 74.5% a trivial site-shortcut "
    "classifier achieves on this same cohort -- requires evaluation on a "
    "cohort where grade is not collinear with site. We investigated "
    "concrete options rather than treating this as unobtainable by "
    "default: TCIA's BRATS-TCGA-GBM/LGG collections would have let us "
    "reuse this paper's existing preprocessing pipeline unmodified, since "
    "they are prepared by the same group behind BraTS itself, but the "
    "freely downloadable portion consists exactly of the 102 HGG and 65 "
    "LGG subjects already inside our 369-subject training pool (verified "
    "by matching subject counts), with the only non-overlapping subjects "
    "(33 GBM + 43 LGG) held behind the NIH Controlled Data Access Policy, "
    "a credentialed institutional process outside this project's scope. "
    "A non-gated alternative (e.g., REMBRANDT) exists only as raw DICOM "
    "rather than pre-skull-stripped, co-registered NIfTI, meaning it "
    "would require building and validating an entirely new preprocessing "
    "pipeline whose own mismatches could introduce a different, "
    "uncontrolled confound rather than resolve this one. We report this "
    "specifically rather than state the limitation without investigating "
    "it."
)
h2("B.  Biological and Radiological Interpretation")
txt(
    "Age's contribution (Table V: 0.9071 alone, and most of the gap "
    "between metadata-free and metadata-fused models) is plausibly less "
    "a subtle image-independent signal than a strong epidemiological "
    "prior: glioblastoma incidence rises sharply with age and peaks in "
    "the 55-85 range, while lower-grade astrocytomas and oligodendrogliomas "
    "are comparatively more common in younger adults -- a pattern "
    "reflected in WHO grading criteria and clinical risk stratification "
    "long before deep learning was applied to it."
)
txt(
    "Age fusion, on this reading, lets the model incorporate a "
    "well-established clinical prior that pure image classification "
    "cannot see, rather than encoding a novel biological relationship."
)
txt(
    "T1 (non-contrast) outranking T1ce in occlusion importance (Table "
    "XIII) is a genuinely counter-intuitive finding, since contrast "
    "enhancement via blood-brain-barrier disruption is a textbook HGG "
    "marker; we do not have a confirmed mechanism and offer this as "
    "hypothesis rather than established explanation. One possibility is "
    "that enhancement in T1ce is spatially concentrated within a small "
    "region of a single 2D slice, while grade-correlated structural "
    "information -- mass effect, midline shift, signal heterogeneity "
    "associated with necrosis or high cellularity -- is present more "
    "diffusely in native T1 and is redundantly available across other "
    "channels; occlusion importance measures what the trained model "
    "happens to rely on, not what contains the most clinically specific "
    "signal in principle."
)
txt(
    "This finding should not be read as evidence that contrast "
    "enhancement is clinically unimportant for grading -- only that, in "
    "this architecture and dataset, native T1 carried more of the signal "
    "the model actually learned to use. A controlled channel-ablation "
    "study (retraining with each modality individually withheld, rather "
    "than occluding a converged model) would be needed to confirm this "
    "rather than infer it post hoc."
)
txt(
    "The model's own attention showing a smaller correct-vs-incorrect "
    "Dice gap than Grad-CAM (Table XII: 0.151 vs. 0.145, against 0.122 "
    "vs. 0.067) is consistent with what the attention module actually "
    "computes: a spatial distribution over image tokens conditioned on "
    "age alone (Section IV-D), not on the predicted class. Grad-CAM's "
    "gradient is class-discriminative by construction and should be "
    "expected to differ sharply between a confidently correct and an "
    "incorrect prediction; age-conditioned attention has no comparable "
    "reason to shift with correctness, since age does not change between "
    "the correct and incorrect case for a given subject."
)
txt(
    "This supports reading the attention weights as showing where the "
    "fusion mechanism looks, largely independent of whether that look "
    "leads to a correct grade, rather than as a correctness-predictive "
    "signal in its own right."
)
txt(
    "Taken together, we read these results as consistent with, rather "
    "than newly revealing, established glioma biology: age and gross "
    "morphology jointly carry real grade-discriminative information, "
    "broadly mirroring the pre-test reasoning a neuroradiologist already "
    "applies, and the model's coarse hemisphere-level localization "
    "(Section VI-F) is compatible with genuine tumor signal without "
    "constituting evidence of fine-grained radiological understanding. "
    "We are cautious not to overstate this: every interpretation in this "
    "subsection is a plausible reading of correlational evidence from a "
    "single dataset and architecture, not a validated mechanistic claim."
)
h2("C.  Limitations")
for lim in [
    "No external validation: internal 5-fold CV on 369 subjects from a "
    "single, single-year benchmark cannot support a claim of clinical "
    "robustness on its own. Section VI-D's site-stratified stress test "
    "and quantified confound bound are real evidence, not a substitute "
    "for it; Section VII-A details the concrete access barriers found "
    "when we investigated obtaining a genuinely external cohort.",
    "2D slice-level representation discards volumetric context available "
    "across the full MRI series; multi-slice or 3D-aware modeling may "
    "recover infiltrative margins a single best-slice heuristic misses.",
    "Cross-attention's advantage over concatenation is not statistically "
    "established at n=10 (Section VI-A), and the repeated-seed protocol "
    "was not extended to the segmentation-free setting or to every "
    "ablation variant, given the compute budget already committed to the "
    "corrections documented in Appendix A.",
    "Explainability overlap (Dice 0.11-0.15, Section VI-F) supports only "
    "coarse hemisphere-level localization, and its per-modality/failure-"
    "mode findings are correlational, computed once without a held-out "
    "replication of the explainability analysis itself.",
    "The model excludes molecular markers (IDH mutation, 1p/19q "
    "codeletion) now part of WHO 2021 integrated diagnosis, which could "
    "improve LGG sensitivity without the leakage concern that excludes "
    "survival/resection status (Section III-B).",
    "Given an 18.1% default-threshold HGG miss rate and ECE=0.14 "
    "(Section VI-E), this model is positioned only as decision support, "
    "not autonomous diagnosis.",
    "The dataset contains only glioma cases; nothing here evaluates the "
    "model against other intracranial pathologies (meningioma, "
    "metastasis) a real triage deployment would also encounter, so a "
    "positive prediction is only interpretable conditional on the case "
    "already being a glioma.",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(lim); sf(r, size=11)
txt(
    "Every number in Sections IV-VI is computed directly from a saved "
    "model checkpoint or a freshly executed training run under the "
    "protocol stated, none estimated or interpolated (full audit trail: "
    "Appendix A).",
    sb=4, sa=4
)

# ============================================================================
# VIII. CONCLUSION
# ============================================================================
h1("VIII.  Conclusion")
txt(
    "This paper's central contribution is not BrainFusionLite as an "
    "architecture, but a demonstration of how multimodal glioma grading "
    "should be evaluated under realistic deployment assumptions -- with "
    "BrainFusionLite serving as the case study through which that "
    "demonstration is made concrete rather than as the paper's point in "
    "itself. Five specific, independently verified findings support this "
    "framing: leakage matters (age alone recovers most, but not all, of "
    "a retrospective metadata vector's predictive power, Section III-B); "
    "oracle preprocessing matters (removing the segmentation oracle "
    "costs an image-only baseline 7.2 AUC points, Section VI-B); "
    "patient-level, multi-seed validation matters (cross-attention's "
    "apparent edge over concatenation does not survive seed replication, "
    "Section VI-A); site confounding matters (a trivial, image-blind "
    "classifier reaches 74.5% accuracy on this cohort using site "
    "identity alone, Section VI-D); and calibration matters (the default "
    "operating threshold misses 18.1% of HGG cases despite a headline "
    "AUC above 0.93, Section VI-E). None of these five findings is "
    "specific to cross-attention fusion -- each would apply to "
    "essentially any multimodal architecture evaluated on this "
    "benchmark under the same conditions, which is why we regard the "
    "evaluation methodology, not the architecture, as this paper's most "
    "durable contribution.",
    sb=4
)
txt(
    "The resulting evidence is mixed by design, not by accident: "
    "BrainFusionLite's gain over an image-only baseline holds up under "
    "this scrutiny, while its gain over simple concatenation does not, "
    "and internal cross-validation alone leaves a quantified, "
    "non-trivial share of the model's accuracy attributable to a "
    "dataset-level confound rather than confirmed pathology signal. We "
    "take the position that this mixed picture, reported plainly, is "
    "more useful to the field than a single favorable headline number "
    "-- and that the specific gaps it leaves open (Section VII-C) are a "
    "more actionable research agenda than a claim of a solved problem "
    "would be. A genuinely external, "
    "cross-institution validation cohort is the single highest-priority "
    "item on that agenda. Beyond it, five further directions follow "
    "directly from specific, named gaps in this evaluation rather than "
    "from generic aspiration: replacing the intensity-based slice "
    "heuristic with a learned, fold-strict localization model whose own "
    "error is propagated into evaluation (Appendix A-5); extending the "
    "repeated-seed protocol to the segmentation-free setting and every "
    "ablation variant, not only the oracle-slice comparisons reported "
    "here (Section VI-A); a controlled channel-ablation study to test "
    "the T1-versus-T1ce hypothesis raised in Section VII-B rather than "
    "infer it from occlusion alone; molecular-marker integration "
    "(IDH, 1p/19q) alongside 3D volumetric modeling to move past "
    "single-slice, imaging-only grading; and a prospective study of "
    "radiologist agreement and decision impact under the workflow in "
    "Figure 3, since retrospective accuracy on a benchmark is not the "
    "same claim as demonstrated clinical utility."
)
txt(
    "Reproducibility statement: all preprocessing, training, and "
    "analysis scripts described in this paper and Appendix A were "
    "implemented against the publicly available BraTS 2020 training set "
    "and are available from the authors on request; every number "
    "reported is computed directly from a saved fold checkpoint or a "
    "freshly executed run rather than estimated. Data statement: all "
    "imaging and clinical data used are drawn exclusively from the "
    "publicly released, pre-de-identified BraTS 2020 training collection "
    "[17], [18]; no additional patient data were collected, and no "
    "re-identification of subjects was attempted at any stage, including "
    "in the site-stratification analysis of Section VI-D, which uses "
    "only the collection-provenance metadata BraTS itself distributes.",
    size=10, sb=4, sa=6
)

# ============================================================================
# REFERENCES
# ============================================================================
h1("References")
refs = [
    "[1]  Q. T. Ostrom et al., \"CBTRUS Statistical Report: Primary Brain and CNS Tumors Diagnosed in the United States in 2014-2018,\" Neuro-Oncology, vol. 23, Suppl 3, pp. iii1-iii105, 2021.",
    "[2]  D. N. Louis et al., \"The 2021 WHO Classification of Tumors of the Central Nervous System: a summary,\" Neuro-Oncology, vol. 23, no. 8, pp. 1231-1251, 2021.",
    "[3]  H. H. Sultan et al., \"Multi-classification of brain tumor images using deep neural network,\" IEEE Access, vol. 7, pp. 69215-69225, 2019.",
    "[4]  I. Hussain et al., \"Multi-grade brain tumor classification using deep CNN with extensive data augmentation,\" J. Comput. Sci., vol. 30, pp. 174-182, 2019.",
    "[5]  P. Afshar et al., \"Brain Tumor Type Classification via Capsule Networks,\" IEEE ICIP, pp. 3129-3133, 2018.",
    "[6]  N. Ghassemi et al., \"Deep neural network with GAN-based data augmentation for brain tumor classification,\" Biomed. Signal Process. Control, vol. 57, 2020.",
    "[7]  A. Dosovitskiy et al., \"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,\" ICLR, 2021.",
    "[8]  M. Tan and Q. V. Le, \"EfficientNet: Rethinking Model Scaling for CNNs,\" ICML, pp. 6105-6114, 2019.",
    "[9]  A. Cheerla and O. Gevaert, \"Deep learning with multimodal representation for pancancer prognosis prediction,\" Bioinformatics, vol. 35, no. 14, pp. i446-i454, 2019.",
    "[10] S. C. Huang et al., \"Fusion of medical imaging and EHRs using DL: systematic review,\" NPJ Digit. Med., vol. 3, p. 136, 2020.",
    "[11] P. Mobadersany et al., \"Predicting cancer outcomes from histology and genomics using CNNs,\" PNAS, vol. 115, no. 13, pp. E2970-E2979, 2018.",
    "[12] R. J. Chen et al., \"Multimodal Co-Attention Transformer for Survival Prediction in Gigapixel Pathology,\" ICCV, pp. 3995-4005, 2021.",
    "[13] X. Li et al., \"Cross-modal attention network for multi-modal medical image analysis,\" IEEE TPAMI, vol. 44, no. 9, 2022.",
    "[14] A. Vaswani et al., \"Attention is All You Need,\" NeurIPS, vol. 30, 2017.",
    "[15] R. R. Selvaraju et al., \"Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,\" ICCV, pp. 618-626, 2017.",
    "[16] W. Sun, C. Song, C. Tang, C. Pan, P. Xue, J. Fan, and Y. Qiao, \"Performance of deep learning algorithms to distinguish high-grade glioma from low-grade glioma: A systematic review and meta-analysis,\" iScience, vol. 26, no. 6, 2023.",
    "[17] B. H. Menze et al., \"The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS),\" IEEE Trans. Med. Imaging, vol. 34, no. 10, pp. 1993-2024, 2015.",
    "[18] S. Bakas et al., \"Advancing The Cancer Genome Atlas Glioma MRI Collections with Expert Segmentation Labels,\" Sci. Data, vol. 4, p. 170117, 2017.",
    "[19] I. Loshchilov and F. Hutter, \"Decoupled Weight Decay Regularization,\" ICLR, 2019.",
    "[20] E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville, \"FiLM: Visual Reasoning with a General Conditioning Layer,\" AAAI, 2018.",
    "[21] M. D. Zeiler and R. Fergus, \"Visualizing and Understanding Convolutional Networks,\" in ECCV, 2014, pp. 818-833.",
    "[22] Q. Chen, L. Wang, Z. Deng, R. Wang, L. Wang, C. Jian, and Y.-M. Zhu, \"Cooperative multi-task learning and interpretable image biomarkers for glioma grading and molecular subtyping,\" Medical Image Analysis, 2025 (online Dec. 2024).",
    "[23] Y. Shi, W. Jiang, L. Zhou, et al., \"Radiomics-based machine learning for glioma grade classification: a multicenter study with SHapley Additive exPlanations interpretability analysis,\" Translational Cancer Research, vol. 14, no. 10, 2025.",
    "[24] D. Xu, X. Wang, J. Cai, and P.-A. Heng, \"Cross-modality Guidance-aided Multi-modal Learning with Dual Attention for MRI Brain Tumor Grading,\" arXiv:2401.09029, 2024. [Preprint; no peer-reviewed venue found as of this writing -- checked directly rather than assumed.]",
    "[25] \"A Lightweight Multimodal Xception Network for Glioma Grading Using MRI Images,\" International Journal of Imaging Systems and Technology, Wiley, 2024. DOI: 10.1002/ima.70001.",
    "[26] \"GliomaCNN: An Effective Lightweight CNN Model in Assessment of Classifying Brain Tumor from Magnetic Resonance Images Using Explainable AI,\" Computer Modeling in Engineering & Sciences (CMES), vol. 140, no. 3, 2024.",
]
for r_ in refs:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(r_); sf(run, size=10)

doc.add_page_break()

# ============================================================================
# APPENDIX A: DEVELOPMENT HISTORY AND DEPRECATED CONFIGURATIONS
# ============================================================================
h1("Appendix A:  Development History and Deprecated Configurations")
txt(
    "This appendix documents the peer-review process this paper's method "
    "went through, the design choices it superseded, and the numbers "
    "each correction replaced. It is preserved in full, separately from "
    "the main text, for transparency and reproducibility -- so a reader "
    "encountering an earlier draft, preprint, or cited number can "
    "reconcile it against the final method described in Sections III-VI "
    "-- without the main text reading as a response-to-reviewers document.",
    italic=True, sb=4, sa=6
)

h2("A-1.  Peer-Review Correspondence")
txt(
    "Table A-I maps each of seven peer-review comments to where it is "
    "resolved in the main text and, where applicable, what it superseded."
)
tbl(
    ["#", "Comment", "Resolved in", "Superseded material"],
    [
        ["1", "Clinical metadata (survival, resection) leaks post-treatment outcome", "Sec. III-B", "A-3"],
        ["2", "Cross-attention module's softmax is mathematically degenerate", "Sec. IV-D", "A-4"],
        ["3", "Best-slice selection uses an expert tumor-mask oracle unavailable at deployment", "Sec. III-C, VI-B", "A-5"],
        ["4", "Ablation/baseline comparison used unequal training epochs and a single seed", "Sec. V-A, VI-A, VI-C", "A-5, A-7"],
        ["5", "No external validation or contemporary benchmark comparison", "Sec. VI-D, VI-G, VII-A", "--"],
        ["6", "Clinical safety framing understates the danger of missed HGG cases", "Sec. VI-E, VII-A", "A-6"],
        ["7", "Explainability evidence is qualitative-only with no failure cases", "Sec. VI-F", "--"],
    ],
    caption_text="Table A-I: Peer-review correspondence table."
)

h2("A-2.  Superseded Headline Numbers")
txt(
    "The reported headline AUC changed four times while addressing "
    "Table A-I's comments; Table A-II records each value in order so a "
    "number encountered elsewhere (a preprint, a slide) can be "
    "identified rather than treated as a discrepancy."
)
tbl(
    ["AUC", "Configuration", "Superseded because"],
    [
        ["0.9748 +/- 0.0086", "Original design: retrospective metadata (incl. survival/resection), single-token attention, oracle slices, 30 epochs", "Comments 1, 2, 3, 4 -- leakage, degenerate attention, oracle slices, unequal epochs"],
        ["0.9520 +/- 0.0367", "Age-only metadata, single-token attention (still degenerate), oracle slices, 10 epochs", "Comment 2 -- attention mechanism not yet corrected"],
        ["0.9530 +/- 0.0261 (single seed) / 0.9563 [0.9413, 0.9714] (2-seed pooled)", "Age-only metadata, corrected spatial attention (Sec. IV-D), oracle slices, 10 epochs", "Comment 3 -- still uses the segmentation oracle"],
        ["**0.9365 +/- 0.0310**", "**Age-only metadata, corrected spatial attention, segmentation-free slices, 10 epochs (Table VII)**", "**Current, fully corrected, deployable result**"],
    ],
    caption_text="Table A-II: Evolution of the reported headline AUC across corrections."
)
txt(
    "Each drop traces to a specific correction, not noise: leakage "
    "removal cost real AUC; fixing the degenerate attention (Sec. A-4) "
    "cost essentially nothing; removing the oracle (Table VI) cost the "
    "image-only baseline dearly but the proposed model comparatively "
    "little."
)

h2("A-3.  Original Retrospective Metadata")
txt(
    "The original metadata vector was 6-dimensional: [Age_norm, "
    "Survival_days, one-hot Extent_of_Resection (GTR/STR/NA), a "
    "missingness flag]. This reached AUC=0.9165 as a metadata-only "
    "model, and contributed most of the gap to the original 0.9748 "
    "headline figure. Peer review correctly identified that Survival_days "
    "and Extent_of_Resection are observed only after treatment, so this "
    "vector leaks outcome information into a task framed as pre-"
    "treatment grading. It is retained in the main text only as a "
    "labeled, non-deployable reference row (Table V) to quantify how "
    "much predictive power depended on the leaking variables: age alone "
    "(0.9071) recovers most, but not all, of the retrospective vector's "
    "power (0.9165), a gap of 0.0094 AUC attributable to the leaking "
    "features specifically."
)

h2("A-4.  Original Cross-Attention Design and Its Degenerate Softmax")
txt(
    "The original fusion design set Q=f_img, K=V=f_meta, each a single "
    "token (R^{1x1x256}) -- unlike the corrected design of Section IV-D, "
    "where roles are inverted and K/V contain 49 spatial tokens. For any "
    "single-key softmax:"
)
eq("softmax([s]) = e^s / sum_{i=1}^{1} e^s = e^s/e^s = [1]  for all s", "A-1")
txt(
    "The attention weight is always exactly 1 regardless of input, so "
    "this module computed a fixed linear transform of f_meta, not "
    "attention, despite being described as BrainFusionLite's central "
    "architectural contribution in earlier drafts. Table A-III compares "
    "the degenerate design against its correction under otherwise "
    "identical, leakage-free (age-only), oracle-slice, matched-epoch "
    "conditions."
)
tbl(
    ["Design", "AUC (5-fold, seed 42)"],
    [
        ["Original (degenerate single-token) attention", "0.9520 +/- 0.0367"],
        ["Corrected (49-token spatial) attention (Sec. IV-D)", "0.9530 +/- 0.0261"],
    ],
    caption_text="Table A-III: Correcting the degenerate softmax cost nothing in "
                 "measured accuracy (paired t p=0.881) while reducing fold-to-fold "
                 "variance."
)
txt(
    "Correcting the mathematics cost nothing in measured performance "
    "relative to the flawed design it replaced; it did not, however, "
    "establish that cross-attention beats simpler fusion, which an "
    "earlier single-seed comparison had suggested and Section VI-A's "
    "repeated-seed check subsequently revised to a null result."
)

h2("A-5.  Original Mask-Oracle Ablation (Unequal Training Budget)")
txt(
    "Table A-IV is the original ablation study referenced by peer-review "
    "comment 4: metadata, fusion mechanism, and slice selection were all "
    "held at their original (leakage-containing, oracle-slice) settings, "
    "and -- critically -- the final row was trained for 30 epochs while "
    "every other row used 10, confounding architecture with training "
    "budget. It is preserved here for the historical record; Table V and "
    "Table VIII report the matched-epoch replacement comparisons this "
    "paper now relies on."
)
tbl(
    ["Variant", "Metadata", "Fusion", "Epochs", "AUC"],
    [
        ["Image only (EfficientNet-B0)", "No", "--", "10", "0.9412"],
        ["Metadata only (MLP, no image)", "Retrospective", "--", "10", "0.9165"],
        ["Simple concatenation", "Retrospective", "Concat", "10", "0.9665"],
        ["Cross-attention (1 head)", "Retrospective", "Single-token", "10", "0.9663"],
        ["Cross-attention (4 heads, no FFN)", "Retrospective", "Single-token", "10", "0.9692"],
        ["**Original BrainFusionLite (4 heads + FFN)**", "**Retrospective**", "**Single-token**", "**30**", "**0.9748**"],
    ],
    caption_text="Table A-IV: Original ablation study (unequal epoch budget, "
                 "superseded by Table V and Table VIII)."
)

h2("A-6.  Original Clinical Safety Framing")
txt(
    "An earlier draft's clinical discussion emphasized the reduction in "
    "missed LGG cases achieved by metadata fusion, without adequately "
    "confronting that a missed HGG case is the more dangerous error: it "
    "can delay aggressive chemoradiotherapy for a tumor with median "
    "survival measured in months. Section VI-E's full calibration, "
    "decision-curve, and threshold-sweep analysis -- and Section VII-A's "
    "explicit discussion of this asymmetry -- replace that framing; the "
    "fully corrected model's default-threshold HGG miss rate (18.1%, "
    "Table X) is in fact higher than the number the original framing "
    "emphasized, which is exactly why this correction mattered."
)

h2("A-7.  Training Convergence Check (Why 10 Epochs)")
txt(
    "Every comparison in this paper uses a matched 10-epoch budget "
    "(Section V-A) to avoid the unequal-epoch confound documented in "
    "A-5, but a matched budget is only meaningful if it is also a "
    "sufficient one. We check this directly for the paper's most "
    "important comparison -- the deployable configuration, "
    "BrainFusionLiteV2 versus its image-only baseline, both "
    "segmentation-free, seed 42 -- using the per-epoch validation AUC "
    "already recorded during that training run (mean across 5 folds "
    "per epoch), rather than the fold-level best-epoch values reported "
    "elsewhere in this paper."
)
fig(FIG / "fig_epoch_convergence.png", width_in=3.3,
    caption_text="Figure A-1: Mean validation AUC per epoch across 5 folds, "
                 "deployable configuration (parsed from training logs, no "
                 "retraining).")
txt(
    "Both curves rise sharply through epoch 4-5 and are essentially "
    "flat from epoch 6 onward: BrainFusionLiteV2 ranges 0.916-0.928 "
    "across epochs 6-10 (a 0.012 AUC band) and image-only ranges "
    "0.840-0.859 (a 0.019 AUC band), fluctuation consistent with "
    "ordinary batch-level noise rather than continued systematic "
    "improvement. This supports 10 epochs as a reasonable, "
    "non-arbitrary budget for this configuration rather than a "
    "training run cut short mid-convergence. We checked this for the "
    "deployable configuration specifically, as the comparison this "
    "paper's headline result depends on most directly; we did not "
    "re-verify convergence for every ablation variant and seed "
    "individually, and note this as a scope limitation rather than "
    "implying it was checked exhaustively.",
    sa=4
)

doc.save("BrainFusionLite_Paper.docx")
print("Saved -> BrainFusionLite_Paper.docx")

