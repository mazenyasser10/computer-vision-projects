"""Bilingual (English / Arabic) farmer report for one leaf photo.

A report combines the CNN diagnosis, the severity measurement and the
management tips into one self-contained HTML page (images embedded), so it
can be opened on a phone or sent over a messaging app.
"""
from __future__ import annotations

import base64
import html
from dataclasses import dataclass, field

import cv2
import numpy as np

from .advice import (ADVICE, DISCLAIMER_AR, DISCLAIMER_EN, GRADE_TEXT, UNSURE_AR,
                     UNSURE_EN)
from .severity import Severity, overlay

# Below this top-1 probability the report says the model is unsure.
CONFIDENT = 0.5
# Diseases whose damage is mostly mottling, curling or fine stippling rather
# than spots and dead tissue; the colour-based severity under-counts them.
UNDERCOUNTED = {"yellow_leaf_curl_virus", "mosaic_virus", "spider_mites"}
# A "healthy" diagnosis with more discoloured area than this gets a warning.
HEALTHY_WARN_PCT = 10.0


@dataclass
class Report:
    name: str
    label: str
    confidence: float
    runner_up: str
    runner_up_conf: float
    severity_pct: float
    grade: str
    notes_en: list[str] = field(default_factory=list)
    notes_ar: list[str] = field(default_factory=list)

    @property
    def confident(self) -> bool:
        return self.confidence >= CONFIDENT

    def summary(self) -> str:
        a = ADVICE[self.label]
        g_en, g_ar = GRADE_TEXT[self.grade]
        lines = [
            f"{self.name}",
            f"  Diagnosis: {a['en']} ({self.confidence:.0%})  |  التشخيص: {a['ar']}",
            f"  Severity: {self.severity_pct:.1f}% of leaf area, {g_en}  |  شدة الإصابة: {g_ar}",
        ]
        lines += [f"  ! {n}" for n in self.notes_en]
        lines += [f"  - {t}" for t in a["tips_en"]]
        lines.append(f"  Source: {a['source'][1]}")
        return "\n".join(lines)


def build(name: str, probs: dict[str, float], sev: Severity) -> Report:
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    (label, conf), (second, conf2) = ranked[0], ranked[1]
    r = Report(name, label, conf, second, conf2, sev.percent, sev.grade)
    if not r.confident:
        r.notes_en.append(UNSURE_EN)
        r.notes_ar.append(UNSURE_AR)
    if label in UNDERCOUNTED:
        r.notes_en.append("The severity score measures spots and dead tissue, so it "
                          "under-counts the damage this problem causes.")
        r.notes_ar.append("مقياس الشدة يقيس البقع والأنسجة الميتة، لذلك فهو "
                          "يقلّل من تقدير الضرر الذي تسببه هذه المشكلة.")
    if label != "healthy" and sev.grade == "none" and label not in UNDERCOUNTED:
        r.notes_en.append("Hardly any spotted or dead tissue was measured on this leaf, "
                          "which does not fit this diagnosis. Check the plant closely.")
        r.notes_ar.append("لم تُقَس تقريبًا أي بقع أو أنسجة ميتة على هذه الورقة، "
                          "وهذا لا يتفق مع التشخيص. افحص النبات جيدًا.")
    if label == "healthy" and sev.percent > HEALTHY_WARN_PCT:
        r.notes_en.append(f"Classified as healthy, but {sev.percent:.0f}% of the leaf "
                          "looks discoloured. Check the plant closely.")
        r.notes_ar.append(f"صُنّفت الورقة سليمة، لكن {sev.percent:.0f}% من مساحتها "
                          "متغيرة اللون. افحص النبات جيدًا.")
    return r


def _img_tag(bgr: np.ndarray, alt: str, max_side: int = 360) -> str:
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode()
    return f'<img src="data:image/jpeg;base64,{b64}" alt="{html.escape(alt)}">'


CSS = """
body{font-family:'Segoe UI','Noto Sans','Noto Sans Arabic','DejaVu Sans',Arial,sans-serif;
     margin:0;background:#f3f5f0;color:#1d2a1d}
.card{max-width:980px;margin:18px auto;background:#fff;border-radius:14px;
      box-shadow:0 2px 10px rgba(0,0,0,.08);overflow:hidden}
.head{display:flex;justify-content:space-between;align-items:center;padding:14px 20px;
      background:#2f6b3a;color:#fff}
.head h1{font-size:20px;margin:0}
.head .ar{font-size:20px;font-weight:600}
.imgs{display:flex;gap:12px;padding:16px 20px 0}
.imgs figure{margin:0;flex:1;text-align:center}
.imgs img{width:100%;border-radius:8px}
.imgs figcaption{font-size:13px;color:#555;margin-top:4px}
.cols{display:flex;gap:20px;padding:12px 20px 18px}
.col{flex:1}
.col[dir=rtl]{text-align:right}
h2{font-size:22px;margin:6px 0 2px}
.cause{color:#555;font-size:14px;margin-bottom:10px}
.meter{height:12px;background:#e4e8e0;border-radius:6px;overflow:hidden;margin:4px 0 2px}
.meter div{height:100%}
.sev{font-size:15px;margin:2px 0 10px}
.note{background:#fff4d6;border-radius:8px;padding:8px 10px;font-size:14px;margin:8px 0}
ul{padding-inline-start:20px;margin:6px 0}
li{margin:4px 0;font-size:15px;line-height:1.45}
.foot{border-top:1px solid #e6e6e6;padding:10px 20px;font-size:12.5px;color:#555}
.foot a{color:#2f6b3a}
"""

GRADE_COLOUR = {"none": "#3a9d4a", "low": "#9bc53d", "moderate": "#f0a202", "high": "#d7263d"}


def _column(r: Report, lang: str) -> str:
    a = ADVICE[r.label]
    g = GRADE_TEXT[r.grade][0 if lang == "en" else 1]
    e = html.escape
    if lang == "en":
        title, cause = a["en"], a["cause_en"]
        conf = f"Confidence {r.confidence:.0%}"
        second = f"Second guess: {ADVICE[r.runner_up]['en']} ({r.runner_up_conf:.0%})"
        sev = f"Severity: <b>{g}</b>, about {r.severity_pct:.0f}% of the leaf area is affected"
        tips_h, tips, notes = "What to do", a["tips_en"], r.notes_en
    else:
        title, cause = a["ar"], a["cause_ar"]
        conf = f"درجة الثقة {r.confidence:.0%}"
        second = f"الاحتمال الثاني: {ADVICE[r.runner_up]['ar']} ({r.runner_up_conf:.0%})"
        sev = f"شدة الإصابة: <b>{g}</b>، حوالي {r.severity_pct:.0f}% من مساحة الورقة مصابة"
        tips_h, tips, notes = "ماذا تفعل", a["tips_ar"], r.notes_ar
    width = min(100.0, r.severity_pct)
    parts = [
        f"<h2>{e(title)}</h2>",
        f'<div class="cause">{e(cause)} · {e(conf)}<br>{e(second)}</div>',
        f'<div class="meter"><div style="width:{width:.0f}%;'
        f'background:{GRADE_COLOUR[r.grade]}"></div></div>',
        f'<div class="sev">{sev}</div>',
        *[f'<div class="note">{e(n)}</div>' for n in notes],
        f"<h3>{tips_h}</h3><ul>" + "".join(f"<li>{e(t)}</li>" for t in tips) + "</ul>",
    ]
    return "\n".join(parts)


def to_html(r: Report, sev: Severity) -> str:
    a = ADVICE[r.label]
    src_title, src_url = a["source"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leaf report: {html.escape(r.name)}</title><style>{CSS}</style></head>
<body><div class="card">
<div class="head"><h1>Tomato leaf report</h1><span class="ar" dir="rtl">تقرير ورقة الطماطم</span></div>
<div class="imgs">
<figure>{_img_tag(sev.image, "leaf photo")}<figcaption>Photo · الصورة</figcaption></figure>
<figure>{_img_tag(overlay(sev), "affected area")}<figcaption>Affected area in red · المساحة المصابة بالأحمر</figcaption></figure>
</div>
<div class="cols">
<div class="col" lang="en">{_column(r, "en")}</div>
<div class="col" lang="ar" dir="rtl">{_column(r, "ar")}</div>
</div>
<div class="foot">Source: <a href="{html.escape(src_url)}">{html.escape(src_title)}</a><br>
{html.escape(DISCLAIMER_EN)}<div dir="rtl" lang="ar">{html.escape(DISCLAIMER_AR)}</div></div>
</div></body></html>
"""
