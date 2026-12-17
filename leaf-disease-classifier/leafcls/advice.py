"""Farmer-facing names and short management tips, in English and Arabic.

Every tip is a short paraphrase of the cited extension-service page (UC IPM,
University of Minnesota Extension, UF/IFAS). The tips are general guidance
only: product choice, rates and pre-harvest intervals must come from the
product label and the local agricultural extension office.
"""
from __future__ import annotations

from .classes import CLASSES

UC = "https://ipm.ucanr.edu/agriculture/tomato/"

ADVICE = {
    "bacterial_spot": {
        "en": "Bacterial spot", "ar": "التبقع البكتيري",
        "cause_en": "bacterium (Xanthomonas)", "cause_ar": "بكتيريا (زانثوموناس)",
        "tips_en": [
            "Use clean seed and disease-free transplants; the bacterium is carried on seed.",
            "Avoid sprinkler irrigation and rotate with a non-host crop.",
            "Copper sprays give partial control; start at the first signs and repeat in warm, wet weather.",
        ],
        "tips_ar": [
            "استخدم بذورًا وشتلات سليمة خالية من المرض، فالبكتيريا تنتقل مع البذور.",
            "تجنّب الري بالرش، واتبع دورة زراعية بمحصول غير عائل.",
            "الرش بمركبات النحاس يعطي مكافحة جزئية؛ ابدأ عند ظهور أول الأعراض وكرّر في الجو الدافئ الرطب.",
        ],
        "source": ("UC IPM: Bacterial spot of tomato", UC + "bacterial-spot"),
    },
    "early_blight": {
        "en": "Early blight", "ar": "اللفحة المبكرة",
        "cause_en": "fungus (Alternaria)", "cause_ar": "فطر (ألترناريا)",
        "tips_en": [
            "Remove volunteer tomato and potato plants and nightshade weeds.",
            "Rotate crops so infected plant debris has time to break down.",
            "If conditions favour the disease, a protective fungicide can be applied at the first signs.",
        ],
        "tips_ar": [
            "تخلّص من نباتات الطماطم والبطاطس النامية ذاتيًا ومن حشائش العائلة الباذنجانية.",
            "اتبع دورة زراعية حتى تتحلّل بقايا النباتات المصابة.",
            "إذا كانت الظروف ملائمة للمرض يمكن رش مبيد فطري وقائي عند ظهور أول الأعراض.",
        ],
        "source": ("UC IPM: Early blight of tomato", UC + "early-blight/"),
    },
    "late_blight": {
        "en": "Late blight", "ar": "اللفحة المتأخرة",
        "cause_en": "water mould (Phytophthora infestans)", "cause_ar": "فطر بيضي (فيتوفثورا إنفستانس)",
        "tips_en": [
            "Act quickly: late blight spreads fast in cool, wet weather.",
            "Avoid sprinkler irrigation; remove volunteer tomato, potato and nightshade plants.",
            "Protective fungicides are needed in rainy periods; repeat at regular intervals with full coverage.",
        ],
        "tips_ar": [
            "تصرّف بسرعة: اللفحة المتأخرة تنتشر بسرعة في الجو البارد الرطب.",
            "تجنّب الري بالرش، وأزل نباتات الطماطم والبطاطس النامية ذاتيًا وحشائش العائلة الباذنجانية.",
            "يلزم رش مبيد فطري وقائي في الفترات الممطرة، مع التكرار على فترات منتظمة وتغطية كاملة.",
        ],
        "source": ("UC IPM: Late blight of tomato", UC + "late-blight/"),
    },
    "leaf_mold": {
        "en": "Leaf mold", "ar": "عفن الأوراق",
        "cause_en": "fungus (Passalora fulva)", "cause_ar": "فطر (باسالورا فولفا)",
        "tips_en": [
            "Lower humidity: vent or fan greenhouses and tunnels, and keep water off the leaves (drip irrigation).",
            "Space, stake and prune plants so air moves through the canopy.",
            "Disinfect stakes and ties, and remove crop residue at the end of the season.",
        ],
        "tips_ar": [
            "خفّض الرطوبة: هوِّ الصوب والأنفاق، وأبقِ الماء بعيدًا عن الأوراق (الري بالتنقيط).",
            "باعد بين النباتات وادعمها وقلّمها ليمر الهواء بين الأوراق.",
            "طهّر الدعامات والأربطة، وأزل بقايا المحصول في نهاية الموسم.",
        ],
        "source": ("University of Minnesota Extension: Leaf mold of tomato",
                   "https://extension.umn.edu/disease-management/tomato-leaf-mold"),
    },
    "septoria_leaf_spot": {
        "en": "Septoria leaf spot", "ar": "تبقع الأوراق السبتوري",
        "cause_en": "fungus (Septoria lycopersici)", "cause_ar": "فطر (سبتوريا)",
        "tips_en": [
            "Pick off spotted leaves early (no more than a third of the plant).",
            "Water the soil, not the leaves, and mulch under the plants.",
            "Rotate: wait two years before planting tomato or pepper in the same place.",
        ],
        "tips_ar": [
            "انزع الأوراق المبقعة مبكرًا (بما لا يزيد عن ثلث أوراق النبات).",
            "اسقِ التربة لا الأوراق، وضع غطاءً (ملشًا) على التربة تحت النباتات.",
            "اتبع دورة زراعية: انتظر سنتين قبل زراعة الطماطم أو الفلفل في نفس المكان.",
        ],
        "source": ("University of Minnesota Extension: Tomato leaf spot diseases",
                   "https://extension.umn.edu/plant-diseases/tomato-leaf-spot-diseases"),
    },
    "spider_mites": {
        "en": "Spider mites", "ar": "العنكبوت الأحمر",
        "cause_en": "pest (two-spotted spider mite)", "cause_ar": "آفة (أكاروس العنكبوت ذو البقعتين)",
        "tips_en": [
            "Check the undersides of leaves to confirm mites before treating.",
            "Avoid water stress and dust: irrigate regularly and keep paths damp.",
            "Avoid broad-spectrum insecticides that kill natural enemies; if needed, use insecticidal soap or oil on leaf undersides.",
        ],
        "tips_ar": [
            "افحص السطح السفلي للأوراق للتأكد من وجود الأكاروس قبل المعالجة.",
            "تجنّب العطش والغبار: انتظم في الري وحافظ على رطوبة الممرات.",
            "تجنّب المبيدات الحشرية واسعة المدى التي تقتل الأعداء الطبيعية؛ وعند الحاجة استخدم الصابون أو الزيت الزراعي على السطح السفلي للأوراق.",
        ],
        "source": ("UC IPM Pest Notes: Spider mites",
                   "https://ipm.ucanr.edu/home-and-landscape/spider-mites/"),
    },
    "target_spot": {
        "en": "Target spot", "ar": "التبقع الهدفي",
        "cause_en": "fungus (Corynespora cassiicola)", "cause_ar": "فطر (كورينيسبورا)",
        "tips_en": [
            "Start with clean, healthy transplants.",
            "Rotate with non-solanaceous crops; remove weeds, volunteers and crop debris.",
            "No resistant varieties exist, so timely protective fungicide sprays are the main control.",
        ],
        "tips_ar": [
            "ابدأ بشتلات سليمة نظيفة.",
            "اتبع دورة زراعية بمحاصيل من غير العائلة الباذنجانية، وأزل الحشائش والنباتات النامية ذاتيًا وبقايا المحصول.",
            "لا توجد أصناف مقاومة، لذا فالرش الوقائي بالمبيدات الفطرية في الوقت المناسب هو وسيلة المكافحة الرئيسية.",
        ],
        "source": ("UF/IFAS EDIS PP351: Target spot of tomato",
                   "https://edis.ifas.ufl.edu/publication/PP351"),
    },
    "yellow_leaf_curl_virus": {
        "en": "Tomato yellow leaf curl virus", "ar": "فيروس تجعد واصفرار أوراق الطماطم",
        "cause_en": "virus spread by whiteflies", "cause_ar": "فيروس تنقله الذبابة البيضاء",
        "tips_en": [
            "There is no cure for infected plants: remove them while few are infected.",
            "Control whiteflies and cover young plants with fine-mesh row covers.",
            "Next season: plant resistant varieties and virus-free transplants, and control weeds around the field.",
        ],
        "tips_ar": [
            "لا يوجد علاج للنباتات المصابة: أزلها ما دامت الإصابة قليلة.",
            "كافح الذبابة البيضاء وغطِّ النباتات الصغيرة بشبك ناعم (أغطية الخطوط).",
            "في الموسم القادم: ازرع أصنافًا مقاومة وشتلات خالية من الفيروس، وكافح الحشائش حول الحقل.",
        ],
        "source": ("UC IPM: Tomato yellow leaf curl", UC + "tomato-yellow-leaf-curl"),
    },
    "mosaic_virus": {
        "en": "Tomato mosaic virus", "ar": "فيروس موزايك الطماطم",
        "cause_en": "virus (tobamovirus), spread by touch and tools", "cause_ar": "فيروس (توباموفيروس) ينتقل باللمس والأدوات",
        "tips_en": [
            "There is no cure: remove infected plants and keep handling of plants to a minimum.",
            "Strict hygiene: wash hands and disinfect tools between plants.",
            "Next season: use treated seed and resistant varieties.",
        ],
        "tips_ar": [
            "لا يوجد علاج: أزل النباتات المصابة وقلّل لمس النباتات قدر الإمكان.",
            "نظافة صارمة: اغسل يديك وطهّر الأدوات بين النباتات.",
            "في الموسم القادم: استخدم بذورًا معاملة وأصنافًا مقاومة.",
        ],
        "source": ("UC IPM: Tobacco mosaic (tobamoviruses incl. tomato mosaic virus)",
                   UC + "tobacco-mosaic"),
    },
    "healthy": {
        "en": "Healthy", "ar": "سليمة",
        "cause_en": "no disease detected", "cause_ar": "لم يُكتشف مرض",
        "tips_en": [
            "Keep scouting weekly, especially after rain or humid nights.",
            "Water at the base of the plant and keep good spacing for airflow.",
        ],
        "tips_ar": [
            "استمر في فحص النباتات أسبوعيًا، خاصة بعد المطر أو الليالي الرطبة.",
            "اسقِ عند قاعدة النبات وحافظ على مسافات جيدة لمرور الهواء.",
        ],
        "source": ("University of Minnesota Extension: Tomato leaf spot diseases",
                   "https://extension.umn.edu/plant-diseases/tomato-leaf-spot-diseases"),
    },
}

GRADE_TEXT = {
    "none": ("No visible damage", "لا يوجد ضرر ظاهر"),
    "low": ("Low", "خفيفة"),
    "moderate": ("Moderate", "متوسطة"),
    "high": ("High", "شديدة"),
}

DISCLAIMER_EN = ("General guidance from extension services, not a prescription. "
                 "Before spraying, follow the product label and ask your local "
                 "agricultural extension office.")
DISCLAIMER_AR = ("إرشادات عامة من خدمات الإرشاد الزراعي وليست وصفة علاج. "
                 "قبل الرش اتبع تعليمات الملصق على العبوة واستشر مكتب الإرشاد الزراعي المحلي.")

UNSURE_EN = ("The model is not sure. Compare with the second guess and confirm "
             "with an extension agent before treating.")
UNSURE_AR = "النموذج غير متأكد. قارن بالاحتمال الثاني وتأكّد مع المرشد الزراعي قبل المعالجة."

assert set(ADVICE) == set(CLASSES)
