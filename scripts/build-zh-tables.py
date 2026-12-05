"""Build the zh-TW wording tables in src/onprem_llm_evals/rag/zh/ from OpenCC's dictionaries.

Usage: uv run python scripts/build-zh-tables.py <opencc>/data/dictionary

The dictionaries come from OpenCC (https://github.com/BYVoid/OpenCC, Apache-2.0) at
the tag in OPENCC below; this script reads STCharacters.txt, TWVariants.txt, and
TWPhrases.txt from a checkout or download of that tag, and writes:

- simplified.tsv: characters only Simplified Chinese uses, each with its Traditional form;
- traditional.tsv: each Simplified or variant character with the Taiwan form text is
  normalized to before phrases are matched;
- mainland_terms.tsv: mainland terms with the Taiwan term, labelled clear, disputed, or
  blocker (a Taiwan word matched only so that a term inside it is not).

Run it again to check the tables: the output must equal the files in the repo.
"""

import hashlib
import sys
from pathlib import Path

OPENCC = "OpenCC ver.1.4.2 (025f371c76b598d77384fbdab90c937471844d8), Apache-2.0"
OUT = Path(__file__).resolve().parent.parent / "src" / "onprem_llm_evals" / "rag" / "zh"

# Characters OpenCC also lists as their own Traditional form, which the rule leaves out,
# but which text written in Taiwan does not use in modern prose: the Traditional use is
# a radical, a surname, a place, or an archaic word.
ADD_BACK = {
    "万": "surname 万俟 only", "广": "radical only", "据": "拮据 only", "极": "archaic",
    "确": "archaic variant", "种": "surname only", "挂": "variant of 掛 in Taiwan's standard",
    "价": "archaic (servant)", "厂": "radical only", "叶": "archaic (叶韻)", "愿": "archaic (謹愿)",
    "柜": "a tree name", "苹": "archaic (a grass)", "适": "archaic", "筑": "an instrument; Guiyang",
    "帘": "archaic (a tavern flag)", "蜡": "archaic (a sacrifice)", "腊": "archaic (dried meat)",
    "杠": "archaic (a pole)", "蚝": "archaic", "党": "the Tangut people only",
}
# Characters the rule keeps that text written in Taiwan uses in its own right.
EXCLUDE = {"并": "Taiwan's standard keeps 并 as a variant of 並 and 併 and in 并州",
           "苧": "OpenCC's Traditional form of 苎; Taiwan writes 苧麻"}

# OpenCC terms (clear by the rule) that text written in Taiwan also uses commonly, at
# least in one sense; a hit on one is a question for a reader, not a finding.
DISPUTED = {
    "文件": "Taiwan: a document, the documentation", "程序": "Taiwan: a procedure",
    "支持": "Taiwan: to back a person or view", "保存": "Taiwan: to preserve",
    "查看": "common in Taiwan", "運行": "Taiwan: of orbits and systems", "項目": "Taiwan: an item",
    "連接": "common in Taiwan", "創建": "Taiwan: to found", "設置": "Taiwan: to install, set up",
    "添加": "Taiwan: 添加物, to add", "用戶": "Taiwan: a subscriber; 用戶端",
    "函數": "Taiwan: the math term", "參數": "Taiwan's term for a parameter", "性能": "common in Taiwan",
    "優化": "common in Taiwan", "搜索": "Taiwan: a search party", "發送": "Taiwan: to hand out",
    "界面": "Taiwan: 界面活性劑", "查找": "common in Taiwan", "通信": "Taiwan: 通信地址",
    "圖像": "common in Taiwan", "局部": "Taiwan: local, partial", "映射": "Taiwan: the math term",
    "聲明": "Taiwan: a statement", "導入": "Taiwan: to introduce", "導出": "Taiwan: to derive",
    "屏蔽": "common in Taiwan", "公元": "used in Taiwan beside 西元", "禁用": "Taiwan: to ban",
    "截取": "common in Taiwan", "仿真": "Taiwan: lifelike", "刷新": "Taiwan: 刷新紀錄",
    "呼出": "Taiwan: to breathe out", "自行車": "Taiwan: 自行車道", "登錄": "Taiwan: to register",
    "註銷": "Taiwan: to cancel a registration", "窗口": "Taiwan: a service counter",
    "接口": "Taiwan: a physical connector", "字體": "Taiwan: 字體大小", "圖庫": "common in Taiwan",
    "調度": "Taiwan: to dispatch", "調製": "Taiwan: to mix",
}
# Terms OpenCC does not list, seen in answers to the bank's zh-TW questions or common in
# mainland software writing: (Taiwan term, label, reason when disputed).
ADDED = {
    "返回": ("回傳", "disputed", "Taiwan: to go back"), "返回值": ("回傳值", "clear", ""),
    "獲取": ("取得", "disputed", "Taiwan: formal writing"), "實現": ("實作", "disputed", "Taiwan: to realize"),
    "示例": ("範例", "clear", ""), "自定義": ("自訂", "clear", ""), "依賴項": ("相依項目", "clear", ""),
    "用戶體驗": ("使用者體驗", "clear", ""), "文本": ("文字", "disputed", "Taiwan: a text in literature"),
    "質量": ("品質", "disputed", "Taiwan: mass in physics"), "註釋": ("註解", "disputed", "Taiwan: annotation"),
    "響應式": ("響應式", "disputed", "Taiwan: responsive web design"), "回車": ("Enter", "clear", ""),
    "報錯": ("回報錯誤", "clear", ""), "跳轉": ("跳至", "clear", ""), "運維": ("維運", "clear", ""),
    "封裝": ("封裝", "disputed", "Taiwan: IC packaging, encapsulation"),
    "配置": ("設定", "disputed", "Taiwan: 記憶體配置"),
}
# Taiwan words that hold a term across a word boundary: matched first, then dropped.
BLOCKERS = ["用戶端", "數據機", "文字段", "往返", "強調", "協調", "單調", "空調", "色調", "語調", "基調",
            "微調", "低調", "步調", "失調"]


def read(path: Path) -> dict[str, list[str]]:
    table = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, values = line.split("\t")
            table[key] = values.split(" ")
    return table


def header(lines: list[str]) -> str:
    return "".join(f"# {line}\n" if line else "#\n" for line in lines)


def main(dictionary: Path) -> None:
    st = read(dictionary / "STCharacters.txt")
    variants = read(dictionary / "TWVariants.txt")
    taiwan_forms = {value for values in variants.values() for value in values}

    own = {c for c, values in st.items() if c in values}
    by_rule = [c for c in st if c not in own]
    tw_form = [c for c in by_rule if c in taiwan_forms]
    simplified = {c: st[c][0] for c in st if (c not in own and c not in taiwan_forms and c not in EXCLUDE)
                  or c in ADD_BACK}
    assert set(ADD_BACK) <= own and set(EXCLUDE) <= set(by_rule)

    def to_taiwan(c: str) -> str:
        first = st[c][0] if c in st else c
        return variants[first][0] if first in variants else first

    normal = {c: to_taiwan(c) for c in sorted({*st, *variants}) if to_taiwan(c) != c}

    def normalize(text: str) -> str:
        return "".join(normal.get(c, c) for c in text)

    terms: dict[str, tuple[str, str, str]] = {}
    single = []
    for key, values in read(dictionary / "TWPhrases.txt").items():
        if len(key) == 1:
            single.append(key)
            continue
        if values[0] == key:
            label = "blocker"
        elif key in values:
            label = "disputed"
        elif key in DISPUTED:
            label = "disputed"
        else:
            label = "clear"
        assert normalize(key) not in terms, key
        terms[normalize(key)] = (" ".join(values), label, "opencc")
    assert set(DISPUTED) <= {k for k, v in terms.items() if v[2] == "opencc"}, set(DISPUTED) - set(terms)
    for key, (taiwan, label, _) in ADDED.items():
        assert normalize(key) not in terms, key
        terms[normalize(key)] = (taiwan, label, "added")
    for key in BLOCKERS:
        assert key not in terms, key
        terms[key] = (key, "blocker", "added")
    labels = {label: sum(1 for t in terms.values() if t[1] == label) for label in ("clear", "disputed", "blocker")}

    OUT.mkdir(exist_ok=True)
    (OUT / "simplified.tsv").write_text(header([
        f"Characters only Simplified Chinese uses, and their Traditional form. From {OPENCC},",
        "STCharacters.txt and TWVariants.txt, by scripts/build-zh-tables.py:",
        f"- {len(st)} keys of STCharacters.txt (Simplified characters whose Traditional form may differ);",
        f"- {len(own)} left out: OpenCC also lists the character as its own Traditional form (后, 里, 台, 只, 干);",
        f"- {len(tw_form)} left out: Taiwan's standard form per TWVariants.txt ({''.join(tw_form)});",
        f"- {len(EXCLUDE)} left out by hand: " + "; ".join(f"{c} ({why})" for c, why in EXCLUDE.items()) + ";",
        f"- {len(ADD_BACK)} of the {len(own)} put back by hand, Traditional use rare in Taiwan: "
        + "; ".join(f"{c} ({why})" for c, why in ADD_BACK.items()) + ".",
        f"{len(simplified)} characters. Format: Simplified<TAB>Traditional.",
    ]) + "".join(f"{c}\t{t}\n" for c, t in simplified.items()), encoding="utf-8")
    (OUT / "traditional.tsv").write_text(header([
        f"The Taiwan form text is normalized to before terms are matched. From {OPENCC}: a",
        "character of STCharacters.txt becomes its first Traditional form, then any character of",
        f"TWVariants.txt its Taiwan form. {len(normal)} characters. Format: character<TAB>Taiwan form.",
    ]) + "".join(f"{c}\t{t}\n" for c, t in normal.items()), encoding="utf-8")
    (OUT / "mainland_terms.tsv").write_text(header([
        "Mainland terms and the Taiwan term, matched longest first on normalized text (traditional.tsv).",
        f"Source opencc: TWPhrases.txt of {OPENCC}, keys normalized;",
        f"{len(single)} one-character keys left out ({''.join(single)}). Labels:",
        "- blocker: OpenCC's first Taiwan value is the key itself, so Taiwan writes it so by default;",
        "  matched so that a term inside it is not, and not reported;",
        "- disputed: OpenCC lists the key among the Taiwan values, or it is in this script's DISPUTED",
        "  list (Taiwan also uses it in some sense): " + ", ".join(DISPUTED) + ";",
        "- clear: every other term.",
        "Source added: terms and blockers of scripts/build-zh-tables.py (ADDED, BLOCKERS).",
        f"{len(terms)} terms: {labels['clear']} clear, {labels['disputed']} disputed, {labels['blocker']} blocker.",
        "Format: term<TAB>Taiwan term(s)<TAB>label<TAB>source.",
    ]) + "".join(f"{k}\t{v[0]}\t{v[1]}\t{v[2]}\n" for k, v in terms.items()), encoding="utf-8")
    for name in ("simplified.tsv", "traditional.tsv", "mainland_terms.tsv"):
        digest = hashlib.sha256((OUT / name).read_bytes()).hexdigest()[:12]
        print(f"{name}: sha256 {digest}")
    print(f"simplified: {len(simplified)} ({len(by_rule)} by rule, -{len(tw_form)} Taiwan forms, "
          f"-{len(EXCLUDE)} by hand, +{len(ADD_BACK)} put back); traditional: {len(normal)}; "
          f"terms: {labels}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
