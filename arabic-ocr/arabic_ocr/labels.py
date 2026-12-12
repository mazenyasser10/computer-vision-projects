"""Class labels shared by AHCD and Hijja.

Both datasets number the letters 1..28 in the same (standard alphabetical) order.
Hijja adds a 29th class for the isolated hamza (ء). We use 0-based indices
internally: index = dataset_label - 1.
"""

LETTERS = [
    "ا",  # 1 alef
    "ب",  # 2 beh
    "ت",  # 3 teh
    "ث",  # 4 theh
    "ج",  # 5 jeem
    "ح",  # 6 hah
    "خ",  # 7 khah
    "د",  # 8 dal
    "ذ",  # 9 thal
    "ر",  # 10 reh
    "ز",  # 11 zain
    "س",  # 12 seen
    "ش",  # 13 sheen
    "ص",  # 14 sad
    "ض",  # 15 dad
    "ط",  # 16 tah
    "ظ",  # 17 zah
    "ع",  # 18 ain
    "غ",  # 19 ghain
    "ف",  # 20 feh
    "ق",  # 21 qaf
    "ك",  # 22 kaf
    "ل",  # 23 lam
    "م",  # 24 meem
    "ن",  # 25 noon
    "ه",  # 26 heh
    "و",  # 27 waw
    "ي",  # 28 yeh
    "ء",  # 29 hamza (Hijja only)
]

NAMES = [
    "alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh",
    "zain", "seen", "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh",
    "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yeh", "hamza",
]

NUM_CLASSES = len(LETTERS)  # 29
