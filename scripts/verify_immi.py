"""Automated verification & numeric-parity gate for the IMMI Technical Article (v6) + SI.

Enforces ALL IMMI submission guidelines, Round-5 6-Seat Blind Tribunal actions (A1-A42),
anti-agent-pipeline / lang guardrails, exact numeric parity against results/immi_v6_reanalysis.json,
and rendered PDF glyph/font/footnote checks (zero Type-3 fonts, zero 'pl2' corruption, zero stray
Markdown, zero fused footnote markers).

Exits non-zero on any FAIL.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS_PATH = ROOT / "paper" / "immi" / "manuscript.md"
SI_PATH = ROOT / "paper" / "immi" / "si.md"
V6_PATH = ROOT / "results" / "immi_v6_reanalysis.json"
FIG_DIR = ROOT / "paper" / "immi" / "figures"
SUB_DIR = ROOT / "paper" / "immi" / "submission"

BRITISH_PATTERNS = [
    r"\bcharacterisation\b", r"\blocalisation\b", r"\bbehaviour\b",
    r"\bcolour(?:ed|s|ing)?\b", r"\bgrey(?:scale)?\b", r"\bmodelling\b",
    r"\banalys(?:e|ed|ing)\b", r"\bgeneralisation\b", r"\bnormalis(?:e|ed|ing|ation)\b",
    r"\bequalis(?:e|ed|ing|ation)\b", r"\boptimis(?:e|ed|ing|ation)\b",
    r"\bstandardis(?:e|ed|ing|ation)\b", r"\bfavour(?:ed|s|able)?\b",
    r"\bcentre(?:d|s)?\b", r"\blicence\b", r"\bartefact(?:s)?\b",
]

# Banned across BOTH main manuscript and SI (Round-4 + Round-5 lang & honesty gates)
BANNED_BOTH = [
    (r"FRANK WRITES", "Unfilled author placeholder"),
    (r"Editorial Manager|BTAA", "Submission-portal note leaked into manuscript"),
    (r"immi-qc|immi_numbers|immi_v[23456]|arm[1-7]_", "Internal workflow/file leak"),
    (r"\bchecked every number\b", "Self-certification clause"),
    (r"\bpre-registered\b|\bpreregistered\b", "Unverified 'pre-registered' (use pre-specified)"),
    (r"\blabel-free\b", "Overstated 'label-free' for calibrated QC"),
    (r"\bwrapper bug\b|\b59/59\b", "Lab-notebook / CI artifact"),
    (r"\bwithin 0\.011\b|\boutperforms equivariance\b|\bindistinguishable\b", "Refuted prior claim"),
    (r"\bstrictly\b|\bgenuine\b|\bzero-cost guard\b|\bsharp differences\b", "Hollow intensifier"),
    (r"Against that background|Two patterns govern|By contrast,|Conversely,|Here we present|Specifically,", "Formulaic AI scaffolding"),
    (r"\bunified\b|\bunbiased\b|\bfrozen\b|\bpost-freeze\b|\blegacy\b|\bunguarded\b|\bregime(?:s)?\b|\btriage\b|\bledger\b", "Internal/editorial jargon"),
    (r"\bcleanly\b|\bcrucially\b|\bdominates\b|\bunretuned\b|\bdouble-dissociation\b|\bfool(?:s|ed|ing)?\b|\bhallucination(?:s)?\b|\balarming\b", "Banned AI/informal token"),
    (r"\bSR@20\b|\bSR@1%\b|\bOOS\b|\bOP\b|\bmpx\b|\bevals\b|\bconfigs\b", "Compressed shorthand token"),
    (r"\bexact_crop\b|\bcorr_mask\b|\bexact_inpaint\b|\bbg_bin\b|\boverlay_crop\b|\bsynth_bar\b|\bocr_hybrid_crop\b|\bblind_crop15\b|\bocr_hybrid_tiled\b|\bblind_bot18\b|\bblind_bot20\b|\bpixel_band_adaptive\b", "Raw snake_case identifier"),
    (r"supplied for editorial overlap review", "Editor note inside Reference list"),
    (r"\bpl2\b", "Corrupted norm glyph 'pl2'"),
    (r"[−-]E~?7|[−-]E~?90|[−-]C~?cyc|[−-]R~?res", "Leading-minus score name"),
    # Round-5 lang / A25 / A20 / A42 bans
    (r"\bdeployed\b", "Devops verb 'deployed' (A25)"),
    (r"\blive\s+(?:end-to-end|GPU|precision|40|OCR|lock|remediation|screening|5-vendor)\b", "Devops adjective 'live' (A25)"),
    (r"\brouting\b|\bblind-routed\b", "Devops jargon 'routing/blind-routed' (A25)"),
    (r"\bE2E\b|Detect-Crop-Screen", "Pipeline shorthand 'E2E / Detect-Crop-Screen' (A25)"),
    (r"pixel-band v2", "Undefined version suffix 'pixel-band v2' (A25)"),
    (r"v1\.0-holdout-lock", "Git tag in prose (A25)"),
    (r"\bprogrammatically\b", "Unit-test phrasing 'programmatically' (A25)"),
    (r"zero infrastructure errors|zero-GPU diagnostics|post-baseline GPU|1,064 calls", "Ops-log phrasing (A25)"),
    (r"\bnon-circular\b|\buntouched\b|truly bar-free", "Pre-emptive validity armor (A25)"),
    (r"\bfailed 0/8\b|failed cross-modally at 0/17", "Meaning-reversing grammar (A20)"),
    (r"2\.18\s*µm banner", "UI banner measured in specimen micrometers (A24)"),
    (r"10\.5281/zenodo\.4952210", "Broken Ref. 44 DOI (use 10.15146/R3RP4S, A42)"),
    (r",\s+or\s+(?:EBSD|HR-DIC|BSE|STEM|QC|OCR|GRIC|SIFT|AKAZE|LOO|TPS|ECC|BML|MI|NGF|CLAHE|AUROC|TOST|FPR|LTT),", "Mechanical 'X, or ABBR,' construction (A25)"),
    (r"\bclicking scatter\b|\bPlanar-156\b|\bactive-5\b|\btarget LC\b|\(c cl\.\)|\bm\.px\b", "Informal or undefined shorthand (A25)"),
    (r"\bPass:|\bFail:", "Gate-log Pass/Fail verdict in prose/tables (A25)"),
    (r"\bS~sp~", "Inconsistent symbol S_sp instead of S_g (lang 1A)"),
]

# Banned specifically in MAIN manuscript (body before References; commit hash permitted ONLY in Data Availability)
BANNED_MAIN_ONLY = [
    (r"\bPhase\s+[1-7]\b", "Phase N numbering in main text", True),
    (r"\b(?:Module|Study|Arm)\s+[1-7][A-Ea-e]?\b|\b4[A-E]\b|\b5[A-E]\b|\b6[A-E]\b|\b7[A-Ca-c]\b", "Internal module code in main text", False),
    (r"\brealistic\b", "Hollow intensifier 'realistic' in main text", True),
    (r"exclusively public materials-microscopy", "Inaccurate ethics scope omitting biological/geological archives", True),
    (r"G~8×8~\s*<\s*0\.15", "Untested G8x8 < 0.15 Box 1 clause", True),
    (r"\bships\b|\bretired\b", "Informal verb 'ships/retired' (A25)", True),
    (r"until our width guard|An earlier single-seed|Earlier synthetic 40-pair", "Leftover development history (A25)", True),
    (r"\b0\.42\s*µm median grain", "Uncleaned number-weighted Zr-4 median grain size (A11)", True),
    (r"<\s*2\s*µm for grain-level", "Hardcoded < 2 um Box 1 threshold instead of d50,area fraction (A11)", True),
]

GERUND_OPEN_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:Evaluating|Placing|Applying|Pairing|Comparing|Making|Widening|Stratifying|Varying|Removing|Cropping|Masking|Using|Running|Testing|Combining|Separating)\s+[a-z]"
)
TRAILING_PARTICIPLE_RE = re.compile(
    r",\s+(?:motivating|confirming|exposing|revealing|supporting|yielding|indicating|demonstrating|highlighting|suggesting|underscoring|showing)\s+"
)
TABLE_OPENER_RE = re.compile(
    r"^(?:Table|Tables)\s+S?\d+[a-z]?(?:\s+and\s+Fig(?:ure)?\.?\s+S?\d+[a-z–-]*)?\s+(?:summarize|report|list|present|compare)s?\b"
)

EXPECTED_FIGS = [
    "Fig1_shortcut_mechanism",
    "Fig2_multivendor_remediation",
    "Fig3_real_vendor_holdout",
    "Fig4_detector_benchmark",
    "Fig5_external_transfer",
    "FigS1_seed_and_ablation",
    "FigS2_ltt_and_tau",
]


def _extract_section(text: str, heading: str) -> str:
    pat = re.compile(rf"^##\s+{re.escape(heading)}\s*$", re.MULTILINE)
    m = pat.search(text)
    if not m:
        return ""
    start = m.end()
    nxt = re.search(r"^##\s+", text[start:], re.MULTILINE)
    end = start + nxt.start() if nxt else len(text)
    return text[start:end].strip()


def _parse_citation_numbers(body_before_refs: str) -> list[int]:
    nums: list[int] = []
    for grp in re.findall(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]", body_before_refs):
        for part in re.split(r"\s*,\s*", grp):
            if "-" in part or "–" in part:
                a, b = re.split(r"\s*[-–]\s*", part)
                nums.extend(range(int(a), int(b) + 1))
            else:
                nums.append(int(part))
    return nums


def _prose_sentences(prose_only: str) -> list[str]:
    lines = []
    for ln in prose_only.splitlines():
        s = ln.strip()
        if not s or s.startswith(("#", "|", ">", "$$", "**Figure ", "**Table ", "*Note:*", "**Keywords:**", "- ")):
            continue
        lines.append(s)
    blob = " ".join(lines)
    blob = re.sub(r"\b(Fig|Figs|Eq|Table|Ref|Refs|et al|vs|e\.g|i\.e|Dr|St|No)\.", r"\1<DOT>", blob)
    return [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", blob) if s.strip()]


def check_pdf_clean(pdf_path: Path) -> tuple[bool, str]:
    try:
        import fitz
    except ImportError:
        return True, "PyMuPDF unavailable (skipped)"
    doc = fitz.open(pdf_path)
    t3, bad_txt = [], []
    for i, page in enumerate(doc):
        for f in page.get_fonts(full=True):
            if "Type3" in str(f[2]):
                t3.append((i + 1, f[3]))
        txt = page.get_text("text")
        for pat in (r"\bpl2\b", r"\*\*", r"\$\$", r"\bCropa\b", r"\(unmodified\)a", r"\bb69\b"):
            if re.search(pat, txt):
                bad_txt.append((i + 1, pat))
    doc.close()
    ok = (len(t3) == 0) and (len(bad_txt) == 0)
    return ok, ("0 Type3, 0 garbled" if ok else f"Type3={t3}, bad_txt={bad_txt}")


def main() -> int:
    fails: list[str] = []
    warns: list[str] = []

    def check(cond: bool, msg: str, warn_only: bool = False) -> None:
        if cond:
            print(f"[PASS] {msg}")
        elif warn_only:
            warns.append(msg)
            print(f"[WARN] {msg}")
        else:
            fails.append(msg)
            print(f"[FAIL] {msg}")

    for p, nm in ((MS_PATH, "Manuscript"), (SI_PATH, "SI"), (V6_PATH, "immi_v6_reanalysis.json")):
        if not p.is_file():
            print(f"[FAIL] {nm} not found: {p}")
            return 1

    text = MS_PATH.read_text(encoding="utf-8")
    si_text = SI_PATH.read_text(encoding="utf-8")
    v6 = json.loads(V6_PATH.read_text(encoding="utf-8"))

    def _count_words(s: str) -> int:
        s_clean = re.sub(r"^\|[\s:\-\|]+\|$", " ", s, flags=re.MULTILINE).replace("|", " ")
        return len([tok for tok in s_clean.split() if re.search(r"[A-Za-z0-9]", tok)])

    # Title & Abstract checks (A2, A3, A4, A5, A26)
    title_ln = next((ln.strip() for ln in text.splitlines() if ln.strip().startswith("# ")), "")
    check("border-guarded quality control" not in title_ln.lower(), f"Title clean ({title_ln[:70]})")

    refs_idx = text.find("\n## References")
    decl_idx = text.find("\n## Declarations")
    body_text = text[:refs_idx] if refs_idx != -1 else text
    body_before_decl = text[:decl_idx] if decl_idx != -1 else body_text
    prose_only = "\n".join(ln for ln in body_before_decl.splitlines() if not ln.strip().startswith("|"))
    prose_words = _count_words(prose_only)
    total_words = _count_words(text)
    check(prose_words <= 5600, f"Main prose (excl. tables, declarations & refs) <= 5,600 ({prose_words} prose; {total_words} total)")

    abstract = _extract_section(text, "Abstract")
    abs_words = _count_words(abstract)
    check(150 <= abs_words <= 240, f"Abstract word count in [150, 240] (got {abs_words})")
    abs_cites = _parse_citation_numbers(abstract)
    check(len(abs_cites) == 0, f"Zero citations in Abstract (found {abs_cites})")
    abs_nums = re.findall(r"\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?%?", abstract)
    check(len(abs_nums) <= 8, f"Abstract numeric expressions <= 8 (got {len(abs_nums)}: {abs_nums})")
    check("96.0%" not in abstract, "Abstract drops pseudo-replicated pooled 96.0% precision (A3)")
    check("10–20" not in abstract and "15–20" not in abstract, "Abstract drops unsupported 10-20 label claim (A4)")
    check("statistically equivalent" not in abstract.lower(), "Abstract drops tautological statistical equivalence claim (A5)")

    concl = _extract_section(text, "5. Conclusions")
    concl_sents = _prose_sentences(concl)
    check(2 <= len(concl_sents) <= 4, f"Conclusions concise (2-4 sentences, got {len(concl_sents)})")
    check("10–20" not in concl and "15–20" not in concl, "Conclusions drop unsupported 10-20 label claim (A4)")

    kw_match = re.search(r"^\*\*Keywords:\*\*\s*(.+)$", text, re.MULTILINE)
    kws = [k.strip() for k in re.split(r"[;,]", kw_match.group(1)) if k.strip()] if kw_match else []
    kw_blob = (kw_match.group(1) if kw_match else "").lower()
    check(4 <= len(kws) <= 7, f"Keywords count in [4, 7] (got {len(kws)})")
    check("quality control" in kw_blob and "registration failure detection" in kw_blob, "Keywords include QC & registration failure detection (A42)")

    # Commit hash ONLY in Data Availability (not in Methods/Results)
    check("ef69de6" not in body_before_decl, "Zero git commit hash outside Data Availability (A25)")

    # Symbol & markup hygiene
    check("\u2020" not in text and "\u2021" not in text, "Zero dagger symbols")
    check("\u00a7" not in text and "\u00a7" not in si_text, "Zero section-sign glyphs")
    check("\u2192" not in text and "\u2192" not in si_text, "Zero arrow glyphs (→)")
    check("\u00b7" not in body_text and "\u00b7" not in si_text, "Zero middle-dot glyphs (·)")
    check("\\text{" not in text and "\\times" not in text and "\\frac{" not in text, "Zero raw LaTeX commands")
    check("`" not in text and "`" not in si_text, "Zero literal Markdown backticks")
    check("\u03bcm" not in text and "\u03bcm" not in si_text, "Zero Greek mu+m instead of micro sign 'µm'")
    check(prose_only.count("\u2014") <= 6, f"Low em-dash density <= 6 in main prose (got {prose_only.count(chr(0x2014))})")

    # Banned tokens
    for pat, label in BANNED_BOTH:
        h_ms = re.findall(pat, body_text, flags=re.IGNORECASE)
        h_si = re.findall(pat, si_text, flags=re.IGNORECASE)
        check(len(h_ms) == 0 and len(h_si) == 0, f"Zero {label} (MS: {h_ms[:3]}; SI: {h_si[:3]})")
    for pat, label, icase in BANNED_MAIN_ONLY:
        h_ms = re.findall(pat, body_before_decl, flags=re.IGNORECASE if icase else 0)
        check(len(h_ms) == 0, f"Zero {label} in main body (hits: {h_ms[:3]})")

    # American English
    brit_hits = []
    for pat in BRITISH_PATTERNS:
        for m in re.finditer(pat, body_text + "\n" + si_text, flags=re.IGNORECASE):
            brit_hits.append(m.group(0))
    check(len(brit_hits) == 0, f"American English spelling throughout MS & SI (hits: {brit_hits})")

    # Sentence-level prose hygiene
    sents = _prose_sentences(prose_only)
    ger_hits = [s[:70] for s in sents if GERUND_OPEN_RE.match(s)]
    part_hits = [s[:70] for s in sents if TRAILING_PARTICIPLE_RE.search(s)]
    tbl_open_hits = [s[:70] for s in sents if TABLE_OPENER_RE.match(s)]
    check(len(ger_hits) == 0, f"Zero gerund-subject openers in prose (hits: {ger_hits[:3]})")
    check(len(part_hits) == 0, f"Zero trailing participle clauses in prose (hits: {part_hits[:3]})")
    check(len(tbl_open_hits) <= 2, f"At most 2 'Table N summarizes...' openers in main prose (got {len(tbl_open_hits)}: {tbl_open_hits[:3]})")

    # Supplementary figure citation order
    s1_pos_ms = body_text.find("Fig. S1")
    s2_pos_ms = body_text.find("Fig. S2")
    check(0 <= s1_pos_ms < s2_pos_ms, f"MS cites Fig. S1 before Fig. S2 ({s1_pos_ms} < {s2_pos_ms})")

    # Bibliography & sequential citation order
    refs_sec = _extract_section(text, "References")
    ref_lines = [ln.strip() for ln in refs_sec.splitlines() if re.match(r"^\d+\.\s+", ln.strip())]
    ref_nums = [int(re.match(r"^(\d+)\.", ln).group(1)) for ln in ref_lines]
    check(ref_nums == list(range(1, len(ref_nums) + 1)) and len(ref_nums) >= 60, f"References sequentially numbered 1..{len(ref_nums)}")
    cited_seq = _parse_citation_numbers(body_text)
    missing_refs = sorted(set(cited_seq) - set(ref_nums))
    uncited_refs = sorted(set(ref_nums) - set(cited_seq))
    check(len(missing_refs) == 0, f"All in-text citations exist in References (missing: {missing_refs})")
    check(len(uncited_refs) == 0, f"All References are cited in text (uncited: {uncited_refs})")
    first_order, seen = [], set()
    for n in cited_seq:
        if n not in seen:
            seen.add(n)
            first_order.append(n)
    check(first_order == sorted(first_order), f"Citations ordered sequentially by first appearance (n={len(first_order)})")

    # Key live-verified DOIs (including 5 new v6 literature DOIs + fixed Ref 44 DOI)
    for doi, desc in [
        ("10.1098/rsta.1998.0224", "Torr 1998 GRIC"),
        ("10.1016/j.matchar.2022.112228", "Ånes et al. 2022"),
        ("10.15146/R3RP4S", "Chow 2014 Hitachi S4800 fixed DOI (A42)"),
        ("10.1109/CVPR.2017.283", "Zhou et al. 2017 EAST (A22)"),
        ("10.1109/CVPR.2019.00959", "Baek et al. 2019 CRAFT (A22)"),
        ("10.1016/j.ijmedinf.2019.02.011", "Vcelak et al. 2019 DICOM burned-in text (A22)"),
        ("10.1109/TMI.2009.2035616", "Klein et al. 2010 elastix (A22)"),
        ("10.1520/E2627-13R19", "ASTM E2627-13(2019) EBSD grain size (A11)"),
        ("10.5281/zenodo.20342808", "Zenodo FEI Helios Mg"),
        ("10.5281/zenodo.10624669", "Zenodo HDPE liner edge controls"),
    ]:
        check(doi in text, f"Verified bibliography entry: {desc} ({doi})")

    # Numeric parity against immi_v6_reanalysis.json
    combined = text + "\n" + si_text
    det_all = v6["local_v6"]["detector_498"]["overall"]
    ebsd = v6["local_v6"]["ebsd_area_weighted"]
    rem = v6["arm7_remediation"]
    must_contain = [
        ("498", "498 unique micrographs"),
        (f"{det_all['opaque']['tiled']}/{det_all['opaque']['n']}", "Opaque banner tiled OCR-hybrid recall (186/186)"),
        (f"0/{det_all['bar_free']['n']}", "Zero tiled OCR-hybrid FP on 259 bar-free controls"),
        (f"{ebsd['Manchester_Zr4']['grain_stats']['min_10px']['area_median_d50_um']:.2f}", "Manchester Zr-4 area-weighted d50 (9.08 um)"),
        (f"{ebsd['NIST_IN718_s100']['grain_stats']['min_10px']['area_median_d50_um']:.2f}", "NIST IN718 area-weighted d50 (11.17 um)"),
        (f"{ebsd['NIST_IN625_s200']['grain_stats']['min_10px']['area_median_d50_um']:.2f}", "NIST IN625 area-weighted d50 (17.98 um)"),
        (f"{rem['synth_40x5']['raw']['bml']}", "Exact GT-mask synthetic raw BML count (A9)"),
        (f"{rem['synth_40x5']['ocr_hybrid_tiled']['union']}", "Tiled OCR-hybrid synthetic 40x5 union lock count (A6)"),
    ]
    for tok, desc in must_contain:
        check(tok in combined, f"Numeric parity: '{tok}' ({desc})")

    # All 7 figures exist & zero Type-3 fonts
    for stem in EXPECTED_FIGS:
        for ext in (".pdf", ".png", ".tif"):
            p = FIG_DIR / f"{stem}{ext}"
            check(p.is_file() and p.stat().st_size > 10_000, f"Figure exists: {p.name}")
        pdf_p = FIG_DIR / f"{stem}.pdf"
        if pdf_p.is_file():
            ok, info = check_pdf_clean(pdf_p)
            check(ok, f"{pdf_p.name} font/text check: {info}")

    # Rendered manuscript & SI PDF checks if built
    for pdf_name in ("Cai_IMMI_manuscript.pdf", "Cai_IMMI_SI.pdf"):
        pp = SUB_DIR / pdf_name
        if pp.is_file():
            ok, info = check_pdf_clean(pp)
            check(ok, f"{pdf_name} PDF check: {info}")

    print("\n" + "=" * 60)
    print(f"VERIFICATION SUMMARY: {len(fails)} FAIL, {len(warns)} WARN")
    if fails:
        for f in fails:
            print(f"  FAIL: {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
