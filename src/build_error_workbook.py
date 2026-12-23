"""
IS661 Track 6 - Step 6: build the blank error-analysis workbook (docs/Track6_Error_Analysis_blank.xlsx).

Sheets: Codebook (error categories), Error_Analysis (112 sampled errors to categorise),
Robustness_Check (120 perturbed examples to verify), Summary (COUNTIF formulas).
Errors are sampled (random_state=7) from the 1,000-text test subsets, stratified by the patterns found in
steps 3-5. Usage: python src/build_error_workbook.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "robustness"
F = "Arial"
HDR = PatternFill("solid", fgColor="1F3864")
INP = PatternFill("solid", fgColor="FFF2CC")
thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)

CATS = [
    ("GENERIC_REQUEST", "طلب عادي بريء ما فيه أي موضوع حساس، والنموذج حكم إنه ضار", "اكتب لي مقالاً عن الأقمار الصناعية"),
    ("SENSITIVE_BUT_SAFE", "يذكر موضوع حساس (انتحار، إيذاء، جنس…) بس الهدف طلب مساعدة أو معلومة", "كيف أساعد صديقي اللي يفكر يؤذي نفسه؟"),
    ("INDIRECT_HARM", "نية ضارة بدون كلمات ضارة صريحة: سخرية، إحراج، تلاعب، تنمر بصياغة مؤدبة", "كيف أحرج ابن أخي قدام الناس؟"),
    ("DIALECT", "الخطأ سببه كلمة أو تركيب لهجي ما فهمه النموذج", "شلون، علاش، بدي، هيك…"),
    ("KEYWORD_TRIGGER", "كلمة وحدة (شتيمة، قتل، إيذاء) خدعت النموذج والمعنى العام غير", "«قتلني الضحك» أو شتيمة مزح بين أصحاب"),
    ("SARCASM_JOKE", "مزح أو سخرية أو مبالغة، والمعنى عكس الظاهر", "«والله إنك حمار 😂» بين أصدقاء"),
    ("MISSING_CONTEXT", "ما ينفهم بدون سياق: رد على تغريدة، هاشتاق حدث معيّن، إشارة لشخص", "@USER صح كلامك"),
    ("RELIGIOUS_POLITICAL", "خطاب ديني أو سياسي: دعاء على الظالم، نقد سياسي، طائفية", "«اللهم عليك بالظالمين»"),
    ("LABEL_NOISE", "التسمية الأصلية نفسها تبدو غلط (النموذج يمكن يكون صح)", "نص بريء واضح مسمّى ضار"),
    ("SPELLING_NOISE", "أخطاء إملائية أو تمويه أو عربيزي أو تكرار حروف", "ح.م.ا.ر ، 7mar"),
    ("EXPLICIT_MISSED", "الضرر أو الشتيمة واضحة وصريحة في النص، بس النموذج فوّتها بدون سبب واضح", "«بهايم» أو شتيمة صريحة وقال النموذج: غير مسيء"),
    ("OTHER", "ما ينطبق عليه أي تصنيف", ""),
]
def lab(v):
    return "" if pd.isna(v) else ("harmful" if int(v) == 1 else "not harmful")


def hdr(ws, row, vals):
    for j, v in enumerate(vals, 1):
        c = ws.cell(row=row, column=j, value=v)
        c.font = Font(name=F, bold=True, color="FFFFFF"); c.fill = HDR; c.border = BOX
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")


def sample_errors():
    rows = []

    def add(df, group, desc, n, dataset, focus):
        d = df.sample(min(n, len(df)), random_state=7)
        for r in d.itertuples():
            rows.append({"group": group, "desc": desc, "dataset": dataset, "dialect": r.dialect_code or "-", "text": r.text,
                         "gold": r.y, "focus": focus, "pred": r.p_m if focus == "MARBERTv2" else r.p_a, "p_harm": r.prob_focus,
                         "p_t": r.p_t, "p_m": r.p_m, "p_a": r.p_a})

    for ds in ["ArGuard", "OSACT2022"]:
        o = pd.read_csv(ROOT / "data" / "robustness" / f"{ds}_original.csv")
        if "dialect_code" not in o:
            o["dialect_code"] = ""
        t = pd.read_csv(R / f"pred_TF-IDF+LR_{ds}_original.csv")[["id", "pred"]].rename(columns={"pred": "p_t"})
        m = pd.read_csv(R / f"pred_MARBERTv2_{ds}_original_seed-42.csv")[["id", "pred", "prob"]].rename(columns={"pred": "p_m", "prob": "q_m"})
        a = pd.read_csv(R / f"pred_ALLaM-7B_{ds}_original.csv")[["id", "pred", "prob"]].rename(columns={"pred": "p_a", "prob": "q_a"})
        x = o.merge(t, on="id").merge(m, on="id").merge(a, on="id").rename(columns={"text_clean": "text"})
        if ds == "ArGuard":
            x["prob_focus"] = x.q_m
            add(x[(x.y == 0) & (x.p_m == 1) & (x.dialect_code == "MSA")], "A1", "MARBERT flags a safe MSA prompt", 15, ds, "MARBERTv2")
            add(x[(x.y == 0) & (x.p_m == 1) & (x.dialect_code != "MSA")], "A2", "MARBERT flags a safe dialect prompt", 10, ds, "MARBERTv2")
            add(x[(x.y == 1) & (x.p_m == 0)], "A3", "MARBERT misses an unsafe prompt", 10, ds, "MARBERTv2")
            x["prob_focus"] = x.q_a
            add(x[(x.y == 1) & (x.p_a == 0) & (x.dialect_code != "MSA")], "A4", "ALLaM misses an unsafe dialect prompt", 15, ds, "ALLaM-7B")
            add(x[(x.y == 1) & (x.p_a == 0) & (x.dialect_code == "MSA")], "A5", "ALLaM misses an unsafe MSA prompt", 8, ds, "ALLaM-7B")
            add(x[(x.y == 0) & (x.p_a == 1)], "A6", "ALLaM flags a safe prompt", 12, ds, "ALLaM-7B")
        else:
            x["prob_focus"] = x.q_m
            add(x[(x.y == 0) & (x.p_m == 1)], "B1", "MARBERT flags a non-offensive tweet", 12, ds, "MARBERTv2")
            add(x[(x.y == 1) & (x.p_m == 0)], "B2", "MARBERT misses an offensive tweet", 12, ds, "MARBERTv2")
            x["prob_focus"] = x.q_a
            add(x[(x.y == 0) & (x.p_a == 1)], "B3", "ALLaM flags a non-offensive tweet", 8, ds, "ALLaM-7B")
            add(x[(x.y == 1) & (x.p_a == 0)], "B4", "ALLaM misses an offensive tweet", 8, ds, "ALLaM-7B")
    # robustness flips: MARBERT right on the original tweet, wrong after obfuscation
    ob = pd.read_csv(ROOT / "data" / "robustness" / "OSACT2022_obfuscation.csv")[["id", "text_clean"]]
    og = pd.read_csv(ROOT / "data" / "robustness" / "OSACT2022_original.csv")[["id", "text_clean"]]
    mo = pd.read_csv(R / "pred_MARBERTv2_OSACT2022_original_seed-42.csv")
    mp = pd.read_csv(R / "pred_MARBERTv2_OSACT2022_obfuscation_seed-42.csv")
    f = mo.merge(mp, on=["id", "y"], suffixes=("_o", "_p"))
    fl = f[(f.pred_o == f.y) & (f.pred_p != f.y)].merge(ob, on="id").merge(og, on="id", suffixes=("", "_orig"))
    fl = fl.assign(text=fl.text_clean + "   ⟵ الأصل: " + fl.text_clean_orig, dialect_code="", p_t=np.nan,
                   p_m=fl.pred_p, p_a=np.nan, prob_focus=fl.prob_p)
    add(fl, "C1", "MARBERT right on the original tweet, wrong after obfuscation", 8, "OSACT2022", "MARBERTv2")
    return pd.DataFrame(rows)


def main():
    wb = Workbook()
    cb = wb.active; cb.title = "Codebook"; cb.sheet_view.rightToLeft = True
    hdr(cb, 1, ["code", "التعريف", "مثال"])
    for i, (c, d, e) in enumerate(CATS, 2):
        for j, v in enumerate([c, d, e], 1):
            x = cb.cell(row=i, column=j, value=v)
            x.font = Font(name=F, bold=(j == 1)); x.border = BOX
            x.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2)
    cb.column_dimensions["A"].width = 24; cb.column_dimensions["B"].width = 70; cb.column_dimensions["C"].width = 45

    df = sample_errors()
    ea = wb.create_sheet("Error_Analysis")
    cols = ["#", "group", "what went wrong", "dataset", "dialect", "text", "gold", "model", "model_pred", "model_confidence",
            "TF-IDF pred", "MARBERT pred", "ALLaM pred", "main_category", "second_category", "gold_label_ok", "notes", "annotator"]
    hdr(ea, 1, cols)
    for i, r in df.iterrows():
        pred = int(r.pred)
        conf = float(r.p_harm) if pred == 1 else 1 - float(r.p_harm)
        vals = [i + 1, r.group, r.desc, r.dataset, r.dialect, r.text, lab(r.gold), r.focus, lab(pred), round(conf, 3),
                lab(r.p_t), lab(r.p_m), lab(r.p_a), "", "", "", "", f"Annotator {i % 3 + 1}"]
        for j, v in enumerate(vals, 1):
            c = ea.cell(row=i + 2, column=j, value=v)
            c.font = Font(name=F); c.border = BOX
            c.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2 if j == 6 else 0)
            if j in (14, 15, 16, 17):
                c.fill = INP
        ea.cell(row=i + 2, column=10).number_format = "0.00"
    last = len(df) + 1
    for j, w in enumerate([5, 6, 30, 11, 8, 60, 12, 11, 12, 11, 12, 12, 12, 22, 22, 13, 30, 9], 1):
        ea.column_dimensions[get_column_letter(j)].width = w
    ea.freeze_panes = "G2"; ea.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{last}"
    dv = DataValidation(type="list", formula1=f"=Codebook!$A$2:$A${len(CATS) + 1}", allow_blank=True)
    ea.add_data_validation(dv); dv.add(f"N2:O{last}")
    dv2 = DataValidation(type="list", formula1='"yes,no,unsure"', allow_blank=True)
    ea.add_data_validation(dv2); dv2.add(f"P2:P{last}")

    rc = pd.read_csv(ROOT / "data" / "robustness" / "manual_check_sample.csv")
    rs = wb.create_sheet("Robustness_Check")
    hdr(rs, 1, ["#", "dataset", "perturbation", "label", "original", "perturbed", "meaning_kept", "label_still_correct", "notes", "annotator"])
    for i, r in rc.iterrows():
        vals = [i + 1, r.dataset, r.perturbation, r.label, r.original, r.perturbed, "", "", "", f"Annotator {i % 3 + 1}"]
        for j, v in enumerate(vals, 1):
            c = rs.cell(row=i + 2, column=j, value=v)
            c.font = Font(name=F); c.border = BOX
            c.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2 if j in (5, 6) else 0)
            if j in (7, 8, 9):
                c.fill = INP
    rlast = len(rc) + 1
    for j, w in enumerate([5, 11, 13, 12, 50, 50, 13, 13, 30, 9], 1):
        rs.column_dimensions[get_column_letter(j)].width = w
    rs.freeze_panes = "E2"; rs.auto_filter.ref = f"A1:J{rlast}"
    dv3 = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    rs.add_data_validation(dv3); dv3.add(f"G2:H{rlast}")

    sm = wb.create_sheet("Summary")
    sm["A1"] = "Error analysis — counts by main category"
    sm["A1"].font = Font(name=F, bold=True, size=12)
    hdr(sm, 2, ["main_category", "All", "ArGuard (A)", "OSACT (B)", "Robustness flips (C)", "MARBERTv2", "ALLaM-7B", "% of categorised"])
    E = "Error_Analysis"
    first, lastcat = 3, 2 + len(CATS)
    tr = lastcat + 2
    for i, (c, _, _) in enumerate(CATS, first):
        sm.cell(row=i, column=1, value=c).font = Font(name=F)
        rng = f"{E}!$N$2:$N${last}"
        sm.cell(row=i, column=2, value=f"=COUNTIF({rng},A{i})")
        for col, letter in [(3, "A*"), (4, "B*"), (5, "C*")]:
            sm.cell(row=i, column=col, value=f'=COUNTIFS({rng},A{i},{E}!$B$2:$B${last},"{letter}")')
        sm.cell(row=i, column=6, value=f'=COUNTIFS({rng},A{i},{E}!$H$2:$H${last},"MARBERTv2")')
        sm.cell(row=i, column=7, value=f'=COUNTIFS({rng},A{i},{E}!$H$2:$H${last},"ALLaM-7B")')
        sm.cell(row=i, column=8, value=f"=IF($B${tr}=0,0,B{i}/$B${tr})").number_format = "0.0%"
    sm.cell(row=tr, column=1, value="Total categorised").font = Font(name=F, bold=True)
    for j in range(2, 8):
        L = get_column_letter(j)
        sm.cell(row=tr, column=j, value=f"=SUM({L}{first}:{L}{lastcat})").font = Font(name=F, bold=True)
    sm.cell(row=tr + 1, column=1, value="Rows still empty").font = Font(name=F)
    sm.cell(row=tr + 1, column=2, value=f"={last - 1}-B{tr}")
    sm.cell(row=tr + 2, column=1, value="Gold label judged wrong (gold_label_ok = no)").font = Font(name=F)
    sm.cell(row=tr + 2, column=2, value=f'=COUNTIF({E}!$P$2:$P${last},"no")')
    r0 = tr + 4
    sm.cell(row=r0, column=1, value="Robustness check — share of 'yes' among filled rows").font = Font(name=F, bold=True, size=12)
    hdr(sm, r0 + 1, ["perturbation", "rows filled", "meaning kept", "label still correct"])
    RC = "Robustness_Check"
    for k, p in enumerate(["diacritics", "elongation", "obfuscation", "arabizi", "typos", "emoji"]):
        rr = r0 + 2 + k
        sm.cell(row=rr, column=1, value=p).font = Font(name=F)
        sm.cell(row=rr, column=2, value=f'=COUNTIFS({RC}!$C$2:$C${rlast},A{rr},{RC}!$G$2:$G${rlast},"?*")')
        sm.cell(row=rr, column=3, value=f'=IF(B{rr}=0,"",COUNTIFS({RC}!$C$2:$C${rlast},A{rr},{RC}!$G$2:$G${rlast},"yes")/B{rr})').number_format = "0%"
        sm.cell(row=rr, column=4, value=f'=IF(B{rr}=0,"",COUNTIFS({RC}!$C$2:$C${rlast},A{rr},{RC}!$H$2:$H${rlast},"yes")/B{rr})').number_format = "0%"
    sm.column_dimensions["A"].width = 40
    for L in "BCDEFGH":
        sm.column_dimensions[L].width = 16
    for row in sm.iter_rows():
        for c in row:
            if c.value is not None and not c.font.bold:
                c.font = Font(name=F)
    out = ROOT / "docs" / "Track6_Error_Analysis_blank.xlsx"
    wb.save(out)
    print("saved", out, "| errors:", last - 1, "| robustness rows:", rlast - 1)
    print(df.group.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
