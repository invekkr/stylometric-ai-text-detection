"""Assemble the report and write Word + PDF."""
import re, subprocess, sys
from pathlib import Path
import pypdf
from content_front import chapters_1_to_3, prelims, REFS, TITLE
from content_back import chapters_4_to_7, load, f3, pts, CFG
import render

HERE = Path(__file__).resolve().parent
FINAL_DIR = HERE.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
STYLE = dict(body=11.5, lh=1.32, pm=6)
STYLE["lh"] = float(sys.argv[1]) if len(sys.argv) > 1 else 1.15
NAME = "final_report"


def abstract():
    R, M, D, S, E, I, G, tr, te = load()
    r = lambda c, k: R[(R.config == c) & (R.classifier == k)].iloc[0]
    best = R.sort_values("accuracy", ascending=False).iloc[0]
    return [
        "Large language models can now write text that is hard to tell apart from human writing, which creates a need for detection methods that are cheap, transparent and easy to inspect. Many published detectors are large neural networks whose decisions cannot easily be explained. This project examines the opposite end of the spectrum: interpretable linguistic and stylometric features combined with traditional machine-learning classifiers.",
        "The study is a controlled comparative evaluation. Five feature configurations (lexical and stylometric; sentence length and punctuation; readability and part-of-speech; TF-IDF; and a combined set) were crossed with three classifiers (Logistic Regression, Linear SVM and Random Forest), giving exactly 15 experiments run under identical conditions. A balanced sample of "
        f"{len(tr):,} training texts and {len(te):,} test texts was drawn from the MAGE benchmark (ten domains, 27 generators). Imputation, scaling and TF-IDF vocabularies were fitted on training data only.",
        f"Lexical and stylometric features were the strongest single group for all three classifiers (accuracy {f3(r('FC1', 'LR').accuracy)} to {f3(r('FC1', 'RF').accuracy)}), ahead of TF-IDF ({f3(r('FC4', 'SVM').accuracy)} to {f3(r('FC4', 'RF').accuracy)}), while sentence-length, punctuation, readability and POS features were weak with linear classifiers (about 0.60). Combining all groups improved every classifier, and Random Forest on the combined set gave the best result (accuracy {f3(best.accuracy)}, F1 {f3(best.f1)}, ROC-AUC {f3(best.roc_auc)}). Random Forest was the best classifier on every configuration. Even the best model wrongly flagged {100 * best.fp / (best.fp + best.tn):.1f}% of human texts as AI.",
        "The results apply to in-domain evaluation on one dataset and one sample; no cross-domain claim is made. The work partly confirms earlier findings on the value of lexical-richness features and adds a single-group, multi-classifier comparison.",
        "**Keywords:** AI-generated text detection; stylometry; linguistic features; TF-IDF; Logistic Regression; Linear SVM; Random Forest; MAGE.",
    ]


def assemble():
    blocks = chapters_1_to_3() + chapters_4_to_7()
    reg = render.Registry(REFS)
    reg.number(blocks)
    # resolve all citations in text order first so that numbering follows first appearance
    order_probe = []
    for b in blocks:
        for piece in ([b[1]] if b[0] in ("p", "h1", "h2", "h3") else (b[1] if b[0] in ("ul", "ol") else
                      ([b[3]] if b[0] == "fig" else ([b[2]] + [str(c) for row in b[4] for c in row] if b[0] == "table" else [])))):
            if isinstance(piece, str):
                render.resolve(reg, re.sub(r"\{(?:fig|table|eq):[a-z0-9_]+\}", "", piece))
    return blocks, reg


def short(t):
    t = t.split('. ')[0].split(' (')[0]
    return t.rstrip('.')


def entries(blocks, reg):
    toc, lof, lot = [], [], []
    for b in blocks:
        if b[0] in ("h1", "h2", "h3"):
            toc.append((int(b[0][1]), b[1], b[1]))
        elif b[0] == "fig":
            lab = reg.labels[f"fig:{b[1]}"][0]
            lof.append((1, f"{lab}: {short(render.resolve(reg, b[3]))}", f"{lab}:"))
        elif b[0] == "table":
            lab = reg.labels[f"table:{b[1]}"][0]
            lot.append((1, f"{lab}: {short(render.resolve(reg, b[2]))}", f"{lab}:"))
    toc.append((1, "References", "References"))
    return toc, lof, lot


def chrome_pdf(html_path, pdf_path):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--user-data-dir=/tmp/mp/chromeprof", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={pdf_path}", f"file://{html_path}"], capture_output=True, timeout=300)


def norm(s):
    return re.sub(r"\s+", " ", s.replace("\u00a0", " ")).strip().lower()


def find_pages(pdf_path, keys):
    rd = pypdf.PdfReader(str(pdf_path))
    texts = [norm(p.extract_text() or "") for p in rd.pages]
    start = next(i for i, t in enumerate(texts) if "list of abbreviations" in t and "expansion" in t) + 1
    pages = {}
    for k in keys:
        nk = norm(k)
        rng = range(len(texts) - 1, start - 1, -1) if k == "References" else range(start, len(texts))
        for i in rng:
            if nk in texts[i]:
                pages[k] = i + 1; break
    return pages, len(texts)


def main():
    blocks, reg = assemble()
    toc, lof, lot = entries(blocks, reg)
    pre = prelims(abstract())
    pre.update(toc=toc, lof=lof, lot=lot)
    refs_order = reg.cite_order
    keys = [k for _, _, k in toc + lof + lot]
    html_path = HERE / f"{NAME}.html"; pdf_path = HERE / f"{NAME}.pdf"
    pages = {}
    for it in range(2):
        html = render.to_html(blocks, reg, pre, refs_order, pages, STYLE)
        html_path.write_text(html, encoding="utf-8")
        chrome_pdf(html_path, pdf_path)
        pages, n = find_pages(pdf_path, keys)
        print(f"pass {it + 1}: {n} pages; located {len(pages)}/{len(keys)} entries")
    missing = [k for k in keys if k not in pages]
    if missing:
        print("NOT FOUND:", missing[:10])
    render.to_docx(HERE / f"{NAME}.docx", blocks, reg, pre, refs_order, pages, STYLE)
    print("cited references:", len(refs_order), "of", len(REFS), "unused:", [k for k in REFS if k not in refs_order])
    for ext in ("pdf", "docx"):
        (FINAL_DIR / f"{NAME}.{ext}").write_bytes((HERE / f"{NAME}.{ext}").read_bytes())


if __name__ == "__main__":
    main()
