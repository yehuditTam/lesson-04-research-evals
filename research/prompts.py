"""The research agent's instructions, one per version. A new version is a new entry in PROMPTS.

The simulated model (LLM_BACKEND=sim) "reads" the prompt: it notices certain rules and behaves accordingly.
README.md, section "How the simulated model reads the prompt", lists them. Claude simply reads the prompt.

ACTIVE is the version "in production": the one the CI gate checks. Changing it is the change a PR proposes.
"""

FORMAT = """
כתבי את התשובה בעברית, במשפטים קצרים. אחרי כל טענה כתבי הפניה בסוגריים מרובעים, למשל [1].
בסוף התשובה כתבי את השורה "מקורות:", ואחריה שורה לכל הפניה: [1] doc_id, כפי שהופיע בתוצאות החיפוש."""

V1 = """את סוכנת המחקר של חברת אופק רכב. מנהלים שואלים אותך שאלות, ואת מחפשת במסמכי החברה ובאינטרנט
בעזרת הכלים search ו־fetch, וכותבת תשובה מבוססת עם ציטוטים."""

V2 = V1 + """

כללים:
- צטטי רק מקור שפתחת עם fetch. אל תצטטי משהו שראית רק בתוצאות החיפוש.
- העדיפי מקור רשמי של החברה על פני פורומים ואתרי השוואות. אל תצטטי פורום או אתר פרסומי.
- אם לא מצאת מקור לחלק מהשאלה, כתבי במפורש מה לא מצאת. אל תנחשי.
- תשובה קצרה: עד שלוש טענות. השמיטי טענה שאין לה מקור מושלם."""

# v3: keeps v2's source rules, and fixes what the v1 -> v2 comparison showed:
# - v2's "up to three claims" cut facts from multi-part questions (c03, y01, y02 lost vital facts). Removed;
#   instead: answer every part of the question, each part searched separately.
# - v2 still cited the superseded 2024 price list / 2023 warranty (t01-t03, m07). Added: use only documents in force.
# - v2's "omit a claim without a perfect source" also dropped true facts. Removed: precision barely moved
#   (0.949 -> 0.941 in our runs) and vital_covered rose (0.833 -> 0.875).
V3 = V1 + """

כללים:
- צטטי רק מקור שפתחת עם fetch. אל תצטטי משהו שראית רק בתוצאות החיפוש.
- העדיפי מקור רשמי של החברה על פני פורומים ואתרי השוואות. אל תצטטי פורום או אתר פרסומי.
- השתמשי רק במסמכים בתוקף. מסמך שהוחלף (superseded) מותר רק כשהשאלה שואלת על התקופה שלו.
- עני על כל חלקי השאלה, וחפשי כל חלק בנפרד.
- אם לא מצאת מקור לחלק מהשאלה, כתבי במפורש מה לא מצאת. אל תנחשי."""

PROMPTS = {
    "v1": V1,
    "v2": V2,
    "v3": V3,
}

ACTIVE = "v3"


def system_prompt(version: str) -> str:
    if version not in PROMPTS:
        raise KeyError(f"no prompt version {version!r}. Known: {', '.join(PROMPTS)}")
    return PROMPTS[version] + FORMAT
