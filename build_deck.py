"""Fill the SIH 2026 IDEA template with this project's content.

The template is left structurally untouched: same slide size, masters,
layouts, backgrounds, logos, footers, title styling, team-name badge, fonts
and colours. Only the placeholder body text is replaced, and diagrams are
added in the empty regions the template leaves for them.

Paragraphs are cloned from the template's own paragraph XML so every run
keeps its original size, weight, font and justification -- assigning to
`text_frame.text` would flatten all of that.

    python build_deck.py --out SIH2026-BAS-HAR-Idea.pptx
"""

import argparse
import copy

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# python-pptx's nsmap has no "xml" prefix; this one is fixed by spec.
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

# Colours taken from the template itself.
BLUE = RGBColor(0x00, 0x70, 0xC0)
GREY = RGBColor(0x80, 0x80, 0x80)
RED = RGBColor(0xC0, 0x00, 0x00)
DARK = RGBColor(0x1F, 0x49, 0x7D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CUBE = {"green": RGBColor(0x4C, 0xAF, 0x50), "yellow": RGBColor(0xF5, 0xB3, 0x00),
        "red": RGBColor(0xC0, 0x00, 0x00), "blue": RGBColor(0x00, 0x70, 0xC0)}

PLACEHOLDER = "<<FILL>>"


# --------------------------------------------------------------------------
# text helpers -- clone the template's own paragraph formatting
# --------------------------------------------------------------------------

def _proto_paragraph(tf):
    """First paragraph that actually has a run, to copy formatting from."""
    for p in tf.paragraphs:
        if p.runs:
            return p._p
    raise ValueError("no paragraph with a run to use as a prototype")


def _clone(proto, text, size_pt=None, bold=None, colour=None):
    p = copy.deepcopy(proto)
    runs = p.findall(qn("a:r"))
    for extra in runs[1:]:
        p.remove(extra)
    if not runs:
        raise ValueError("prototype paragraph has no run")
    run = runs[0]
    t = run.find(qn("a:t"))
    t.text = text
    if text != text.strip():
        t.set(XML_SPACE, "preserve")
    rPr = run.find(qn("a:rPr"))
    if rPr is not None:
        if size_pt is not None:
            rPr.set("sz", str(int(size_pt * 100)))
        if bold is not None:
            rPr.set("b", "1" if bold else "0")
        if colour is not None:
            for old in rPr.findall(qn("a:solidFill")):
                rPr.remove(old)
            fill = rPr.makeelement(qn("a:solidFill"), {})
            clr = fill.makeelement(qn("a:srgbClr"), {"val": str(colour)})
            fill.append(clr)
            rPr.insert(0, fill)
    return p


def set_lines(shape, lines):
    """Replace a text box's paragraphs. `lines` are str or (text, **kw) pairs."""
    tf = shape.text_frame
    proto = copy.deepcopy(_proto_paragraph(tf))
    body = tf._txBody
    for p in list(body.findall(qn("a:p"))):
        body.remove(p)
    for line in lines:
        text, kw = (line, {}) if isinstance(line, str) else (line[0], line[1])
        body.append(_clone(proto, text, **kw))


def find(slide, name):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(f"{name} not found on slide")


def set_title(slide, text):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.name.startswith("Title"):
            para = sh.text_frame.paragraphs[0]
            if para.runs:
                para.runs[0].text = text
                for extra in para.runs[1:]:
                    extra._r.getparent().remove(extra._r)
            return sh
    raise KeyError("no title placeholder")


# --------------------------------------------------------------------------
# diagram helpers -- native shapes, template palette
# --------------------------------------------------------------------------

def box(slide, x, y, w, h, text, fill=None, line=BLUE, size=12, bold=False,
        font_colour=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line
    sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = "Arial"
    r.font.color.rgb = font_colour or (WHITE if fill in (BLUE, DARK, RED) else DARK)
    return sh


def label(slide, x, y, w, h, text, size=12, bold=False, colour=DARK,
          align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = "Arial"
    r.font.color.rgb = colour
    return tb


def arrow(slide, x, y, w, h=0.16, colour=BLUE):
    sh = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y),
                                Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = colour
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


# --------------------------------------------------------------------------
# two-run paragraphs: the template's own pointer text, then our answer
# --------------------------------------------------------------------------

def _two_run_para(proto, lead, body, size_pt):
    """`lead` keeps the template's pointer wording in bold; `body` answers it."""
    p = copy.deepcopy(proto)
    runs = p.findall(qn("a:r"))
    for extra in runs[1:]:
        p.remove(extra)
    first = runs[0]
    first.find(qn("a:t")).text = lead
    rPr = first.find(qn("a:rPr"))
    if rPr is not None:
        rPr.set("sz", str(int(size_pt * 100)))
        rPr.set("b", "1")
    if body:
        second = copy.deepcopy(first)
        t = second.find(qn("a:t"))
        t.text = body
        t.set(XML_SPACE, "preserve")
        r2 = second.find(qn("a:rPr"))
        if r2 is not None:
            r2.set("sz", str(int(size_pt * 100)))
            r2.set("b", "0")
        # Must sit directly after the first run: a paragraph ends with
        # <a:endParaRPr>, and a run appended past it is schema-invalid, so
        # PowerPoint silently drops the text.
        first.addnext(second)
    return p


def set_pointers(shape, items):
    """items: (proto_idx, lead, body, size_pt).

    `proto_idx` picks which of the template's own paragraphs to copy
    formatting from -- these boxes mix a styled header paragraph with plainer
    bullet paragraphs, and reusing one prototype for all of them would
    repaint the bullets in the header's colour and underline.
    """
    tf = shape.text_frame
    protos = [copy.deepcopy(p._p) for p in tf.paragraphs]
    fallback = copy.deepcopy(_proto_paragraph(tf))
    body_el = tf._txBody
    for p in list(body_el.findall(qn("a:p"))):
        body_el.remove(p)
    for proto_idx, lead, text, size in items:
        proto = protos[proto_idx] if proto_idx < len(protos) else fallback
        if not proto.findall(qn("a:r")):
            proto = fallback
        body_el.append(_two_run_para(proto, lead, text, size))


# --------------------------------------------------------------------------
# content -- template pointer wording is preserved verbatim in each `lead`
# --------------------------------------------------------------------------

IDEA_TITLE = "ON-BOARD HAR ASSISTANT"

TITLE_FIELDS = [
    (f"Problem Statement ID - {PLACEHOLDER}", dict(size_pt=20)),
    ("Problem Statement Title- AI Human Activity Recognition for On-board "
     "BAS Experiments", dict(size_pt=20)),
    ("Theme- Space Technology", dict(size_pt=20)),
    ("PS Category- Software", dict(size_pt=20)),
    (f"Team ID- {PLACEHOLDER}", dict(size_pt=20)),
    (f"Team Name (Registered on portal)- {PLACEHOLDER}", dict(size_pt=20)),
]

SOLUTION = [
    (0, "Proposed Solution (Describe your Idea/Solution/Prototype)", "", 26),
    (3, "Detailed explanation of the proposed solution",
     " - a laptop watches the operator and validates a five-step procedure "
     "live: lay out the cubes, then build green-yellow-red-blue. It sees the "
     "cubes (YOLO11n), the hands (MediaPipe) and the work surface itself.",
     15),
    (3, "How it addresses the problem",
     " - communication delay makes ground supervision impossible, so it "
     "speaks each step aloud, names the cube it cannot see, and warns the "
     "instant the order goes wrong - offline, hands-free, no downlink.", 15),
    (3, "Innovation and uniqueness of the solution",
     " - it calibrates the work surface, so it can tell a cube standing "
     "behind another from one stacked on it; every verdict cites its "
     "evidence; and it needs zero action labels.", 15),
]

TECHNICAL = [
    (0, "Technologies to be used",
     " (e.g. programming languages, frameworks, hardware) - Python, PyTorch "
     "CUDA, YOLO11n, MediaPipe HandLandmarker, OpenCV, offline Windows "
     "speech. One laptop GPU, no cloud, no network at run time.", 14),
    (1, "Methodology and process for implementation",
     " (see flow below) - detect cubes and hands per frame, read the tower "
     "against a calibrated work surface, validate against the protocol, and "
     "speak the result. Thresholds are in seconds and cube-widths, so one "
     "rule set covers 14-60 fps and four camera views.", 14),
]

FEASIBILITY = [
    (0, "Analysis of the feasibility of the idea",
     " - working prototype today: the full pipeline runs end to end over all "
     "362 recorded trials, on hardware the team already owns.", 14),
    (1, "Potential challenges and risks",
     " - four, each found by measuring our own data (below left).", 14),
    (2, "Strategies for overcoming these challenges",
     " - each one already implemented (below right).", 14),
]

IMPACT = [
    (0, "Potential impact on the target audience",
     " - the crew gain a second pair of eyes that speaks: it calls each step, "
     "names a cube it cannot see, and warns the moment the order goes wrong, "
     "while their hands are busy and their eyes are on the task.", 14),
    (1, "Benefits of the solution (social, economic, environmental, etc.)",
     " - protects costly on-orbit science, adds no hardware and no bandwidth, "
     "and transfers to any ordered assembly or checklist task on the ground.",
     14),
]

REFERENCES = [
    (0, "Details / Links of the reference and research work", "", 18),
    (0, "Ultralytics YOLO11", " - docs.ultralytics.com", 14),
    (0, "MediaPipe Hand Landmarker (Google)",
     " - ai.google.dev/edge/mediapipe", 14),
    (0, "Farha & Gall",
     ", MS-TCN: Multi-Stage Temporal Convolutional Network for Action "
     "Segmentation, CVPR 2019", 14),
    (0, "Lea et al.",
     ", Temporal Convolutional Networks for Action Segmentation and "
     "Detection, CVPR 2017", 14),
    (0, "ISRO", " - Bharatiya Antariksh Station (BAS) programme", 14),
    (0, "Own dataset",
     " - 362 trials, 44 minutes, 4 synchronised views, 3 outcome classes "
     "plus background", 14),
]

RISKS = [
    ("Clip length alone predicts the label (80.1%)",
     "Reads behaviour and geometry, never clip length"),
    ("Four cameras filmed the same trial - split leakage",
     "Trials regrouped by capture time: 102 true trials"),
    ("Depth reads as height: a cube behind another",
     "One-off calibration of the work surface separates them"),
    ("Self-training on auto-labels made the detector worse",
     "Measured and rejected; more human labels is the route"),
]


# --------------------------------------------------------------------------
# per-slide assembly
# --------------------------------------------------------------------------

def slide2_visual(s):
    """What the operator sees: the reference tower and the assistant's line."""
    label(s, 0.67, 4.62, 3.6, 0.24, "REFERENCE TASK  (5 STEPS)", size=11,
          bold=True, colour=GREY)
    side, base = 0.40, 6.62
    for i, name in enumerate(["green", "yellow", "red", "blue"]):
        box(s, 0.67, base - (i + 1) * side, side, side, "", fill=CUBE[name],
            line=CUBE[name], shape=MSO_SHAPE.RECTANGLE)
        label(s, 1.15, base - (i + 1) * side + 0.10, 1.5, 0.24,
              f"{i + 1}. {name}", size=11, colour=DARK)
    arrow(s, 2.85, 5.75, 0.5)

    label(s, 3.65, 4.62, 5.0, 0.24, "LIVE ASSISTANT OUTPUT", size=11,
          bold=True, colour=GREY)
    box(s, 3.65, 4.98, 9.0, 0.66, "STEP 3 OF 5     next: place red on yellow",
        fill=DARK, line=DARK, size=15, bold=True)
    box(s, 3.65, 5.76, 9.0, 0.66,
        "DEVIATION  -  expected yellow, found red      fix step 2",
        fill=RED, line=RED, size=15, bold=True)


def slide3_pipeline(s):
    top, bot, mid, h = 4.92, 5.82, 5.37, 0.68
    ay = mid + h / 2 - 0.08
    box(s, 0.67, mid, 1.35, h, "Camera\nframe", size=11, bold=True)
    arrow(s, 2.12, ay, 0.35)
    box(s, 2.55, top, 2.5, h, "YOLO11n\ncube detection", fill=BLUE, size=11,
        bold=True)
    box(s, 2.55, bot, 2.5, h, "MediaPipe\nhand tracking", fill=BLUE, size=11,
        bold=True)
    arrow(s, 5.18, ay, 0.35)
    box(s, 5.62, top, 2.5, h, "Stack geometry\n(what is built)", size=11)
    box(s, 5.62, bot, 2.5, h, "Action recognition\n(what was done)", size=11)
    arrow(s, 8.25, ay, 0.35)
    box(s, 8.68, mid, 2.15, h, "Protocol\nvalidator", fill=DARK, size=11,
        bold=True)
    arrow(s, 10.95, ay, 0.35)
    box(s, 11.38, mid, 1.27, h, "Step guidance\n+ verdict", size=10, bold=True)


def slide4_risks(s):
    label(s, 0.67, 4.18, 5.4, 0.26, "RISK", size=12, bold=True, colour=RED)
    label(s, 6.25, 4.18, 6.4, 0.26, "MITIGATION ALREADY IN PLACE", size=12,
          bold=True, colour=BLUE)
    y = 4.48
    for risk, fix in RISKS:
        box(s, 0.67, y, 5.4, 0.52, risk, line=GREY, size=11)
        box(s, 6.25, y, 6.4, 0.52, fix, line=BLUE, size=11)
        y += 0.56


def slide5_stats(s):
    stats = [("86.5%", "verdict agreement\nover all 362 clips"),
             ("100%", "stack logic given\nperfect detections"),
             ("28.8 fps", "full pipeline on\none laptop"),
             ("0", "action labels\nrequired")]
    x = 0.67
    for value, caption in stats:
        box(s, x, 4.70, 2.75, 0.92, value, fill=DARK, line=DARK, size=30,
            bold=True)
        label(s, x, 5.72, 2.75, 0.60, caption, size=12, colour=GREY,
              align=PP_ALIGN.CENTER)
        x += 3.03


MEASURED = [
    ("Cube detector mAP@50 (val / test)", "0.903 / 0.867"),
    ("Stack logic on ground-truth boxes", "27 / 27  =  100%"),
    ("End-to-end verdict, all 362 clips", "313 / 362  =  86.5%"),
    ("Duration-only baseline it must beat", "80.1%   (majority 53.9%)"),
    ("Full pipeline, one laptop GPU", "28.8 fps   (detector alone 102)"),
]


def slide6_results(s):
    label(s, 0.67, 4.30, 6.0, 0.26, "MEASURED ON OUR OWN 362-CLIP CORPUS",
          size=12, bold=True, colour=BLUE)
    y = 4.58
    for name, value in MEASURED:
        box(s, 0.67, y, 7.3, 0.40, name, line=GREY, size=11)
        box(s, 8.10, y, 4.55, 0.40, value, fill=DARK, line=DARK, size=11,
            bold=True)
        y += 0.44


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="SIH2026-IDEA-Presentation-Format.pptx")
    ap.add_argument("--out", default="SIH2026-BAS-HAR-Idea.pptx")
    ap.add_argument("--team", default=None)
    ap.add_argument("--ps-id", default=None)
    ap.add_argument("--team-id", default=None)
    args = ap.parse_args()

    prs = Presentation(args.template)
    s1, s2, s3, s4, s5, s6 = [prs.slides[i] for i in range(6)]

    fields = list(TITLE_FIELDS)
    subs = {0: args.ps_id, 4: args.team_id, 5: args.team}
    for i, val in subs.items():
        if val:
            fields[i] = (fields[i][0].replace(PLACEHOLDER, val), fields[i][1])
    set_lines(find(s1, "TextBox 9"), fields)

    set_title(s2, IDEA_TITLE)
    set_pointers(find(s2, "TextBox 8"), SOLUTION)
    slide2_visual(s2)

    set_pointers(find(s3, "TextBox 8"), TECHNICAL)
    slide3_pipeline(s3)

    set_pointers(find(s4, "TextBox 8"), FEASIBILITY)
    slide4_risks(s4)

    set_pointers(find(s5, "TextBox 8"), IMPACT)
    slide5_stats(s5)

    refs = find(s6, "TextBox 8")
    refs.top, refs.height = Inches(2.30), Inches(2.0)
    set_pointers(refs, REFERENCES)
    slide6_results(s6)

    for s in (s2, s3, s4, s5, s6):
        for sh in s.shapes:
            if sh.has_text_frame and sh.name.startswith("Oval"):
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if "Team Name" in r.text:
                            r.text = args.team or PLACEHOLDER

    prs.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
