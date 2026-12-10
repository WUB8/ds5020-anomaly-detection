import re
import sys
from copy import deepcopy

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

SRC, OUT = sys.argv[1], sys.argv[2]
prs = Presentation(SRC)
S = list(prs.slides)


def shape(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    raise KeyError(sid)


def _style(r, ov):
    rPr = r.find(qn("a:rPr"))
    if rPr is None:
        rPr = etree.SubElement(r, qn("a:rPr"))
        r.insert(0, rPr)
    if "bold" in ov:
        rPr.set("b", "1" if ov["bold"] else "0")
    if "italic" in ov:
        rPr.set("i", "1" if ov["italic"] else "0")
    if "size" in ov:
        rPr.set("sz", str(int(ov["size"] * 100)))
    if "color" in ov:
        for f in rPr.findall(qn("a:solidFill")):
            rPr.remove(f)
        sf = etree.Element(qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr")).set("val", ov["color"])
        # solidFill must come before latin/ea/cs fonts
        first_font = None
        for tag in ("a:latin", "a:ea", "a:cs", "a:sym", "a:hlinkClick"):
            first_font = rPr.find(qn(tag))
            if first_font is not None:
                break
        ln = rPr.find(qn("a:ln"))
        if ln is not None:
            ln.addnext(sf)
        elif first_font is not None:
            first_font.addprevious(sf)
        else:
            rPr.insert(0, sf)


def fill(sh, paras, ref_para=0):
    """paras: list of paragraphs; each a str or list of (text, ref_run_idx, overrides) / str."""
    txBody = sh.text_frame._txBody
    ps = txBody.findall(qn("a:p"))
    tmpl = ps[ref_para]
    runs_t = tmpl.findall(qn("a:r"))
    for p in ps:
        txBody.remove(p)
    for para in paras:
        if isinstance(para, str):
            para = [(para, 0, {})]
        newp = deepcopy(tmpl)
        for el in newp.findall(qn("a:r")) + newp.findall(qn("a:br")) + newp.findall(qn("a:fld")):
            newp.remove(el)
        endp = newp.find(qn("a:endParaRPr"))
        for seg in para:
            if isinstance(seg, str):
                seg = (seg, 0, {})
            text, ri, ov = (seg + ({},))[:3] if len(seg) == 2 else seg
            r = deepcopy(runs_t[min(ri, len(runs_t) - 1)])
            r.find(qn("a:t")).text = text
            _style(r, ov)
            if endp is not None:
                endp.addprevious(r)
            else:
                newp.append(r)
        txBody.append(newp)


def label(sh, value):
    """Keep the first run (bold label like 'KEY: '), replace the rest with value."""
    p = sh.text_frame.paragraphs[0]
    runs = p.runs
    runs[1].text = value
    for r in runs[2:]:
        r._r.getparent().remove(r._r)


def one(sh, text):
    fill(sh, [text])


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def remove(slide, ids):
    for sid in ids:
        el = shape(slide, sid)._element
        el.getparent().remove(el)


def move(slide, ids, dx):
    for sid in ids:
        sh = shape(slide, sid)
        sh.left = sh.left + Inches(dx)


# --------------------------------------------------------------- slide 1: title
s = S[0]
one(shape(s, 113), "Anomaly Detection with the Multivariate Normal Distribution")
one(shape(s, 114), "Team 20  ·  Bijun Wu  ·  Kanchan Patkar  ·  Fall 2026")
notes(s, "KANCHAN — 0:15\n"
         "Hi, we're Bijun and Kanchan. Our project asks whether the way you type a password can "
         "tell you apart from someone who stole it, using the multivariate normal distribution.")

# --------------------------------------------------------------- slide 2: agenda
notes(S[1], "KANCHAN — 0:10\n"
            "We'll go from the problem and the math, to the data and our from-scratch method, "
            "then results, a short demo, and what we learned.")

# --------------------------------------------------------------- slide 3: team
s = S[2]
remove(s, range(64, 74))                         # third card
move(s, range(44, 64), 1.545)                    # re-centre the two cards
one(shape(s, 48), "Kanchan Patkar")
fill(shape(s, 49), ["Math and Derivations Lead", "Project leader, Iteration 3"])
one(shape(s, 51), "• Derived the model, d² and its χ² and F laws")
one(shape(s, 52), "• Coded the χ² and F thresholds from scratch")
one(shape(s, 53), "• Built the worked example and assumption checks")
one(shape(s, 58), "Bijun Wu")
fill(shape(s, 59), ["Implementation and Data Lead", "Project leader, Iteration 2"])
one(shape(s, 61), "• Coded MLE, Jacobi eigen-solver, LDLᵀ and Cholesky")
one(shape(s, 62), "• Loaded and cleaned the CMU keystroke data")
one(shape(s, 63), "• Ran the simulation tests and library checks")
notes(s, "KANCHAN 0:15, then BIJUN 0:15 — 0:30 total\n"
         "KANCHAN: I led the math: deriving the model, the distance and its distribution, and the "
         "chi-squared and F thresholds, which I coded from scratch, plus the worked example and the "
         "assumption checks.\n"
         "BIJUN: I led implementation and data: the estimators, the eigen-solver and the LDL and "
         "Cholesky factorizations, the keystroke data pipeline, and the checks against NumPy and SciPy.")

# --------------------------------------------------------------- slide 4: motivation
s = S[3]
B = {"bold": True, "color": "002366"}
fill(shape(s, 59), [
    "Passwords get stolen, but the rhythm of how someone types is hard to copy. "
    "Each typing of a password gives 21 timings: how long each key is held and the gaps between key presses.",
    "",
    [("Question: ", 0, B), ("after seeing 200 typings from one user, can we flag typings by anyone else "
                            "while flagging at most α = 1% of that user's own typings?", 0, {})],
    "",
    [("Measures: ", 0, B), ("false-alarm rate (genuine typings flagged, target α) and detection rate "
                            "(impostor typings flagged), averaged over 51 users.", 0, {})],
])
one(shape(s, 63), "• Timings are correlated: a fast typist is fast on every key, so Σ matters")
one(shape(s, 64), "• Trains on the genuine user only; no impostor examples needed")
one(shape(s, 65), "• The normal model gives a threshold with a stated false-alarm rate α")
one(shape(s, 66), "• Built from course tools: covariance, LDLᵀ, eigendecomposition")
one(shape(s, 67), "• The same idea is used in fraud, fault and intrusion detection")
notes(s, "KANCHAN — 1:00\n"
         "Passwords leak all the time, but how you type them is much harder to copy. Every time someone "
         "types the password we record 21 timings: how long each key is held, and the time between "
         "pressing one key and the next.\n"
         "Our question: if we only see 200 typings from the real user, can we flag typings by anyone else, "
         "while wrongly flagging at most 1 percent of the real user's own typings? That 1 percent is alpha, "
         "the false-alarm rate. We judge success by the false-alarm rate and the detection rate, the share "
         "of impostor typings we catch, averaged over all 51 users.\n"
         "Why a multivariate normal? The timings are strongly correlated, so the covariance matters. "
         "We only need the genuine user's data, and the model gives us a threshold with a stated "
         "false-alarm rate. And it is built entirely from the linear algebra in this course.")

# --------------------------------------------------------------- slide 5: math background
s = S[4]
EQ = {"bold": True, "color": "002366"}
fill(shape(s, 60), [[("x ~ N(μ, Σ).  Score  ", 0, {}), ("d²(x) = (x − μ)ᵀ Σ⁻¹ (x − μ)", 0, EQ)],
                    "For a genuine typing d² ~ χ²(d). Flag x if d² > τ, the (1 − α) quantile, "
                    "so P(false alarm) = α."])
label(shape(s, 62), "If x is normal, d² ~ χ²(d)")
label(shape(s, 64), "Simulation: 1.02% flagged at α = 1%")
one(shape(s, 69), "x: one typing, d = 21 log timings. X: n × d training matrix, n = 200. "
                  "MLEs: μ̂ is d\u00a0×\u00a01 and Σ̂ = (1/n) X_cᵀX_c is d\u00a0×\u00a0d, X_c centred. α: target false-alarm rate.")
label(shape(s, 71), "Σ̂ is d × d and symmetric")
label(shape(s, 73), "Σ̂ must be positive definite")
one(shape(s, 78), "A1 typings i.i.d. (no drift)  ·  A2 multivariate normal  ·  A3 Σ positive definite  ·  "
                  "A4 no outliers in training  ·  A5 n large relative to d (n/d = 9.5)")
label(shape(s, 80), "Five assumptions, A1–A5")
label(shape(s, 82), "Each tested on simulated and real data")
one(shape(s, 87), "Euclidean distance treats every direction the same. Mahalanobis follows the data's shape: "
                  "of two points equally far from the mean, the one that breaks the pattern scores 3× higher.")
label(shape(s, 89), "d² follows the shape of the data")
label(shape(s, 91), "One fixed ellipse: no drift, no heavy tails")
notes(s, "KANCHAN — 1:15\n"
         "We model one user's typings as multivariate normal with mean mu and covariance Sigma. A new typing "
         "is scored by the squared Mahalanobis distance d-squared. If the typing really comes from that normal "
         "distribution, d-squared follows a chi-squared distribution with d degrees of freedom, so if we flag "
         "above the 1 minus alpha quantile, we wrongly flag exactly alpha of genuine typings. In simulation we "
         "get 1.02 percent at alpha 1 percent.\n"
         "Here d is 21 features and n is 200 training typings; mu-hat and Sigma-hat are the maximum-likelihood "
         "estimates, and Sigma-hat has to be positive definite so we can use its inverse.\n"
         "We rely on five assumptions, A1 to A5, and we tested every one.\n"
         "Why not plain distance? In our 2-D worked example two points are the same Euclidean distance from "
         "the mean, but one lies along the correlation and one goes against it: d-squared is 8/3 versus 8, "
         "and only the second is flagged. The limitation: one fixed ellipse per user cannot follow drift "
         "or heavy tails, which matters later. Bijun will show you the data.")

# --------------------------------------------------------------- slide 6: data
s = S[5]
one(shape(s, 60), "CMU Keystroke Dynamics Benchmark (Killourhy & Maxion, 2009)")
one(shape(s, 62), "20,400 typings: 51 users × 400 each, 31 timings")
one(shape(s, 64), "Password .tie5Roanl, 8 sessions × 50 typings")
one(shape(s, 66), "No gaps; users type faster over sessions")
one(shape(s, 73), "Checked: 0 missing, 0 duplicate rows")
one(shape(s, 77), "Dropped 10 UD columns (UD\u00a0=\u00a0DD\u00a0−\u00a0H)")
one(shape(s, 81), "Log of all times (all are > 0)")
one(shape(s, 85), "Split by session: 1–4 train, 5–8 test")
one(shape(s, 89), "No random split; simulation seeds fixed")
one(shape(s, 95), "Per user: X_train is 200 × 21")
one(shape(s, 97), "Summary statistics and plots: src/load.py")
one(shape(s, 99), "Test: 200 genuine + 2,500 impostor typings")
one(shape(s, 101), "Raw CSV not in Git; download step in README")
one(shape(s, 103), "Pipeline:  CSV  >  checks  >  drop UD columns  >  log  >  split by session  >  "
                   "fit one model per user")
notes(s, "BIJUN — 0:45\n"
      "Our data is the CMU keystroke benchmark: 51 people each typed the same password 400 times over "
      "8 sessions, giving 20,400 typings with 31 timings each. There are no missing values.\n"
      "We dropped the 10 up-down latencies, because each is exactly a down-down time minus a hold time; "
      "keeping them makes the covariance singular. We take logs because the times are positive and "
      "right-skewed.\n"
      "For each user we train on sessions 1 to 4, which is 200 by 21, and test on their sessions 5 to 8 "
      "plus 2,500 impostor typings: the first 50 typings of each of the other 50 users.")

# --------------------------------------------------------------- slide 7: method
s = S[6]
KW, NM, TX, CM = "C678DD", "F4A261", "ABB2BF", "7F848E"


def code(sh, lines):
    paras = []
    for ln in lines:
        segs = []
        for text, col in ln:
            segs.append((text, 0, {"color": col}))
        paras.append(segs if segs else [(" ", 0, {})])
    fill(sh, paras)


code(shape(s, 47), [
    [("PROGRAM ", KW), ("KeystrokeAnomaly", NM)],
    [("  INPUT ", KW), ("X_train (n × d), new typings, α", TX)],
    [("  X ← log(X)", TX), ("            all times > 0", CM)],
    [("  mu_hat ← (1/n) X_trainᵀ 1", TX)],
    [("  S_hat ← (1/n) X_cᵀ X_c", TX), ("        X_c centred", CM)],
    [("  L, D ← LDL(S_hat)  ", TX), ("STOP ", KW), ("if a pivot ≤ 0", TX)],
    [("  τ ← F_threshold(α, d, n)", TX), ("  or χ²(d) quantile", CM)],
    [("  FOR ", KW), ("each new typing x:", TX)],
    [("    d² ← mahal2(x, mu_hat, L, D)", TX)],
    [("    FLAG ", KW), ("x ", TX), ("IF ", KW), ("d² > τ", TX)],
    [("  END FOR", KW)],
    [("  COMPARE ", KW), ("every step with NumPy / SciPy", TX)],
    [("  OUTPUT ", KW), ("false-alarm and detection rates", TX)],
    [("END PROGRAM", KW)],
])
one(shape(s, 50), "FUNCTION mahal2(x, mu_hat, L, D)")
code(shape(s, 51), [
    [("  v ← x − mu_hat", TX)],
    [("  solve L w = v", TX), ("   forward subst.", CM)],
    [("  RETURN ", KW), ("Σⱼ wⱼ² / Dⱼ", TX), ("   no inverse", CM)],
])
one(shape(s, 54), "FUNCTION check(S_hat, x): second route")
code(shape(s, 55), [
    [("  Q, Λ ← Jacobi(S_hat)", TX), ("   eigenvectors", CM)],
    [("  W ← Q Λ^(−1/2) Qᵀ", TX)],
    [("  d²_W ← ‖W (x − mu_hat)‖²", TX)],
    [("  ASSERT ", KW), ("d²_W ≈ d²", TX), ("   diff ≤ 3e-12", CM)],
])
notes(s, "BIJUN — 1:00\n"
      "Everything here is from scratch in NumPy, without numpy.linalg or SciPy. We estimate mu-hat and "
      "Sigma-hat, then factor Sigma-hat as L D L-transpose. That factorization does two jobs: if any pivot "
      "D_j is not positive, Sigma-hat is not positive definite and we stop. And it gives d-squared without "
      "ever inverting Sigma: we solve L w = v by forward substitution and sum w_j squared over D_j.\n"
      "The threshold is the small-sample F threshold, which our from-scratch quantile function computes.\n"
      "As a second, independent route we compute eigenvalues with Jacobi rotations, build the whitening "
      "matrix W = Sigma to the minus one-half, and check both routes agree. And every step is compared "
      "against NumPy and SciPy.")

# --------------------------------------------------------------- slide 8: results
s = S[7]
tbl = shape(s, 56).table
rows = [
    ["Method", "Setting", "False alarm", "Detection", "Interpretation"],
    ["Baseline", "Euclidean distance, log features", "14.1%", "77.9%", "Same false alarms, fewer caught; EER 16.8%"],
    ["Our method", "Mahalanobis, raw seconds, χ²", "17.3%", "86.2%", "Textbook threshold, no log"],
    ["Our method", "Mahalanobis, log, χ²", "20.1%", "93.2%", "Log catches more impostors"],
    ["Our method", "Mahalanobis, log, F threshold", "14.1%", "88.9%", "Main result; EER 11.8%"],
    ["Library check", "NumPy inverse, SciPy quantiles", "≤ 7e-16", "—", "Relative difference in d², all 51 users"],
]
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        tf = tbl.cell(i, j).text_frame
        p = tf.paragraphs[0]
        p.runs[0].text = val
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
# bold the main-result row
for j in range(5):
    for r in tbl.cell(4, j).text_frame.paragraphs[0].runs:
        r.font.bold = True

cd = CategoryChartData()
cd.categories = ["Euclidean, log*", "raw, χ²", "raw, F", "log hold, χ²", "log hold, F", "log all, χ²",
                 "log all, F"]
cd.add_series("False-alarm rate (target 1%)", (0.141, 0.173, 0.127, 0.144, 0.111, 0.201, 0.141))
cd.add_series("Detection rate", (0.779, 0.862, 0.799, 0.867, 0.810, 0.932, 0.889))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.42), Inches(2.98),
                        Inches(9.2), Inches(2.16), cd)
gf.name = "Rates chart"
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(9)
ch.legend.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
for ser, col in zip(ch.plots[0].series, ("C8102E", "002366")):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = RGBColor.from_string(col)
pl = ch.plots[0]
pl.gap_width = 60
pl.overlap = -10
pl.has_data_labels = True
dl = pl.data_labels
dl.number_format = "0%"
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(8)
dl.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
va = ch.value_axis
va.maximum_scale = 1.0
va.minimum_scale = 0
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
va.tick_labels.number_format = "0%"
va.tick_labels.number_format_is_linked = False
va.tick_labels.font.size = Pt(8)
va.tick_labels.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
va.format.line.fill.background()
va.has_title = True
va.axis_title.text_frame.text = "Share of typings flagged"
for r in va.axis_title.text_frame.paragraphs[0].runs:
    r.font.size = Pt(9); r.font.bold = False; r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
ca = ch.category_axis
ca.has_title = True
ca.axis_title.text_frame.text = "Distance, features, threshold (Mahalanobis unless marked)"
for r in ca.axis_title.text_frame.paragraphs[0].runs:
    r.font.size = Pt(9); r.font.bold = False; r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
ca.tick_labels.font.size = Pt(9)
ca.tick_labels.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
ca.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
one(shape(s, 57), "Mean over 51 users at α = 1%. *Euclidean threshold set per user to match our false-alarm "
                  "rate (log, F). EER = equal-error rate. No setting reaches the 1% target.")
notes(s, "BIJUN — 1:15\n"
      "Headline: with log features and the F threshold we catch 89 percent of impostors, averaged over "
      "51 users. Compared with the textbook baseline, raw seconds with the chi-squared threshold, false "
      "alarms drop from 17 to 14 percent and detection goes up from 86 to 89 percent.\n"
      "The log transform alone raises detection to 93 percent, but also raises false alarms; the F "
      "threshold, which accounts for estimating mu and Sigma from only 200 typings, brings them back down.\n"
      "Our from-scratch distances match NumPy to a relative difference below 1e-15 for all 51 users, so "
      "the code is right.\n"
      "But look at the red bars: every setting is between 11 and 20 percent false alarms, far above the "
      "1 percent target. We come back to why in a moment.")

# --------------------------------------------------------------- slide 9: demo
s = S[8]
one(shape(s, 46), "KEY PYTHON: LDLᵀ and d² without an inverse")
DF, FN = "61AFEF", "F4A261"
code(shape(s, 47), [
    [("def ", DF), ("my_ldl", FN), ("(S):", TX), ("              # S = L D Lᵀ", CM)],
    [("    d = S.shape[0]; L = np.eye(d); D = np.zeros(d)", TX)],
    [("    for ", KW), ("j ", TX), ("in ", KW), ("range(d):", TX)],
    [("        D[j] = S[j, j] - np.sum(L[j, :j]**2 * D[:j])", TX)],
    [("        if ", KW), ("D[j] <= 0:", TX)],
    [("            raise ", KW), ("ValueError(", TX), ("\"not positive definite\"", "98C379"), (")", TX)],
    [("        r = L[j+1:, :j] @ (L[j, :j] * D[:j])", TX)],
    [("        L[j+1:, j] = (S[j+1:, j] - r) / D[j]", TX)],
    [("    return ", KW), ("L, D", TX)],
    [],
    [("def ", DF), ("my_mahalanobis2", FN), ("(X, mu, L, D):", TX)],
    [("    V = (X - mu).T", TX), ("                 # d × m", CM)],
    [("    W = my_forward_sub(L, V)", TX), ("       # solve L W = V", CM)],
    [("    return ", KW), ("np.sum(W**2 / D[:, None], axis=0)", TX)],
    [],
    [("# live demo: docs/presentation/demo.html (offline page)", CM)],
])
one(shape(s, 49), "96%")
one(shape(s, 51), "Impostors caught for user s030 (log, F)")
one(shape(s, 53), "12%")
one(shape(s, 55), "Genuine typings flagged (target 1%)")
one(shape(s, 57), "68%")
one(shape(s, 59), "Caught if we switch to raw seconds")
one(shape(s, 61), "7e-16")
one(shape(s, 63), "Max relative difference from NumPy")
notes(s, "BIJUN — 1:00 (live demo; have a terminal open in the project folder beforehand)\n"
      "This is the core of our code, simplified slightly: the LDL factorization stops as soon as a pivot is "
      "not positive, and d-squared comes from one forward substitution, with no matrix inverse.\n"
      "LIVE: run   python3 src/demo.py --user s030\n"
      "  -> user s030, a typical user: 96 percent of impostors caught, 12 percent false alarms.\n"
      "Now change one input, the features, to raw seconds:\n"
      "   python3 src/demo.py --user s030 --features raw\n"
      "  -> detection drops to 68 percent. Taking logs matters a lot for this user.\n"
      "(Optional if time: --threshold chi2 raises false alarms from 12 to 15 percent.)\n"
      "BACKUP if the demo fails: the numbers on the right are exactly what the two commands print.")

# --------------------------------------------------------------- slide 10: challenges
s = S[9]
ch_text = {
    60: "No numpy.linalg allowed, so we needed our own eigen-solver, factorization and inverse.",
    62: "Jacobi rotations and LDLᵀ, with every step checked against NumPy/SciPy (max difference 6e-14).",
    67: "With all 31 features Σ̂ is singular, because UD\u00a0=\u00a0DD\u00a0−\u00a0H exactly.",
    69: "The LDLᵀ pivot test caught it (pivot ≈ 6e-18), so we dropped the 10 UD columns.",
    74: "χ² assumes the true μ and Σ are known. We estimate them from n\u00a0=\u00a0200, so χ² gave 4.3% false alarms at α\u00a0=\u00a01%.",
    76: "Hotelling's T² gives the exact law: τ\u00a0=\u00a0d(n+1)/(n−d)·F(d,\u00a0n−d) = 46.2 (χ²: 38.9). Simulation: 1.0%.",
    81: "Raw times are skewed (skewness up to 8.6) and far from normal.",
    83: "Log transform plus Q-Q plots. It helps, but 17 of 21 features still fail normality tests.",
}
for sid, val in ch_text.items():
    label(shape(s, sid), val)
notes(s, "BIJUN — 0:30\n"
      "Four challenges. We couldn't use numpy.linalg, so we wrote Jacobi and LDL ourselves and checked "
      "every step against the libraries. Keeping all 31 features made Sigma singular; our pivot test caught "
      "it. With only 200 typings for 21 features, the chi-squared threshold gave four times too many false "
      "alarms in simulation, so we used the exact F threshold. And the raw times are very skewed; the log "
      "helps, but not enough.")

# --------------------------------------------------------------- slide 11: limitations
s = S[10]
lim = {
    59: "Fit once on sessions 1–4, but typing gets faster (Hotelling test rejects for 51\u00a0of\u00a051 users).",
    60: "Update μ̂ and Σ̂ as new genuine typings arrive.",
    69: "Features stay non-normal after the log; heavy tails (t₃) gave 6× α false alarms.",
    70: "Use a robust covariance estimate or a heavy-tailed (t) model.",
    79: "11–20% false alarms against a 1% target, depending on α and τ.",
    80: "Set τ from held-out genuine typings instead of from theory.",
}
for sid, val in lim.items():
    label(shape(s, sid), val)
for sid, head in ((58, "! Drift Over Time"), (68, "! Model Assumptions"), (78, "! Parameter Sensitivity")):
    p = shape(s, sid).text_frame.paragraphs[0]
    p.runs[0].text = head
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
remove(s, list(range(61, 66)) + list(range(71, 76)) + list(range(81, 86)))   # right-hand column
import os as _os
from pptx.enum.shapes import MSO_SHAPE
FIGDIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "figures")
card = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(5.27), Inches(1.35), Inches(4.65), Inches(3.78))
card.name = "Drift figure card"
card.fill.solid(); card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
card.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9); card.shadow.inherit = False
pic = s.shapes.add_picture(_os.path.join(FIGDIR, "real_typing_time_by_rep.png"),
                           Inches(5.37), Inches(1.43), width=Inches(4.45))
pic.name = "Typing drift figure"
cap = s.shapes.add_textbox(Inches(5.40), Inches(1.43) + pic.height + Inches(0.06), Inches(4.40), Inches(0.62))
cap.name = "Drift caption"
tf = cap.text_frame; tf.word_wrap = True
tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
r = tf.paragraphs[0].add_run()
r.text = ("Total typing time, all 400 typings of four users in order. Everyone speeds up with practice, "
          "so test sessions 5–8 no longer look like training sessions 1–4.")
r.font.size = Pt(9); r.font.italic = True; r.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
notes(s, "KANCHAN — 0:30\n"
      "Thanks, Bijun. So why so many false alarms? The plot on the right shows four users' typing times in "
      "order: everyone gets faster with practice, and a test for a change in mean rejects for all 51 users. "
      "We fit once on sessions 1 to 4, so later genuine typings look like impostors. That drift, plus "
      "non-normal features, explains the gap. The fixes: update the model over time, use a heavier-tailed "
      "model, and set the threshold from held-out genuine typings.\n"
      "(If asked about other limits: one password and 51 users from one lab study; only the first 50 "
      "typings of each other user are used as impostors, the standard protocol.)")

# --------------------------------------------------------------- slide 12: conclusions
s = S[11]
conc = {
    49: "Partly: 89% of impostors are caught, but 14% of genuine typings are flagged, not 1%.",
    55: "LDLᵀ gives d² without an inverse, and its pivots test positive definiteness. "
        "Same Euclidean distance can mean very different d².",
    61: "At the same 14% false-alarm rate, Mahalanobis catches 89% of impostors vs 78% for Euclidean; "
        "EER 11.8% vs 16.8%.",
    67: "Code verified: 1.02% false alarms on simulated data. The real-data gap comes from drift (A1) "
        "and non-normal features (A2).",
    73: "Model drift: refit or update the model as the user keeps typing.",
    79: "Check the assumptions before trusting a threshold, and check our own code two independent ways.",
}
for sid, val in conc.items():
    one(shape(s, sid), val)
notes(s, "KANCHAN — 0:30\n"
      "To answer our question: partly. We catch 89 percent of impostors, but flag 14 percent of genuine "
      "typings instead of 1 percent. Accounting for correlation clearly pays off: at the same false-alarm "
      "rate, plain Euclidean distance catches only 78 percent. The math and the code are verified: on simulated normal data we hit "
      "the target exactly. The gap on real data comes from two broken assumptions, drift and non-normality. "
      "Our main lesson: check the assumptions before you trust a threshold.")

# --------------------------------------------------------------- slide 13: thank you
s = S[12]
one(shape(s, 116), "•  Log features + F threshold catch 89% of impostors (mean of 51 users)")
one(shape(s, 117), "•  Beats Euclidean distance (78% caught), but false alarms are 14%, not 1%")
one(shape(s, 118), "•  Next step: update the model as the user's typing drifts")
one(shape(s, 120), "github.com/WUB8/ds5020-anomaly-detection")
one(shape(s, 112), "20")
notes(s, "KANCHAN — 0:05, then Q&A (about 2 minutes, both answer)\n"
      "Thank you, we're happy to take questions.\n"
      "Likely questions: Why the F threshold? (Sigma and mu are estimated from n = 200, which inflates d²; "
      "F is the exact law for a new point.) Why are false alarms high? (Drift between sessions and "
      "non-normal features.) Why LDL and not the inverse? (Cheaper, more stable, and the pivots test "
      "positive definiteness.)")

# ---------------------------------------------------------------- Bijun's notes from the script
import os, re as _re
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Bijun_speech_script.md")
if os.path.exists(SCRIPT):
    secs = _re.split(r"^## ", open(SCRIPT, encoding="utf-8").read(), flags=_re.M)
    for sec in secs:
        m = _re.match(r"Slide (\d+) · (.+?) \(.*?(\d:\d\d)\)", sec)
        if not m:
            continue
        num, when = int(m.group(1)), m.group(3)
        out, in_code = [], False
        for ln in sec.splitlines()[1:]:
            if ln.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                out.append("RUN:  " + ln)
            elif ln.startswith(">"):
                out.append(ln.lstrip("> ").strip().replace("*", ""))
            elif ln.startswith("*(") or ln.startswith("*Kanchan"):
                out.append(ln.strip("*"))
        text = "\n".join(x for x in out if x)
        if num == 3:
            old = S[2].notes_slide.notes_text_frame.text.split("BIJUN:")[0].rstrip()
            notes(S[2], old + "\nBIJUN: " + text)
        else:
            notes(S[num - 1], f"BIJUN — {when}\n" + text)

prs.save(OUT)
print("saved", OUT)
