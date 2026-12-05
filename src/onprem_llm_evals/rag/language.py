"""Whether an answer is written in Chinese, and which Simplified-only characters it uses.

Both look at the answer outside code blocks and inline code, which hold
identifiers and samples copied from English documentation.

- Chinese: at least one CJK character, and at least as many CJK characters
  as Latin words (runs of ASCII letters). A Chinese sentence naming APIs
  such as `useState` or `maxSurge` without backticks still counts; an English
  answer has no CJK characters at all.
- Simplified-only characters: a hand-written table of 228 common Simplified
  characters whose Traditional form differs and which text written in Taiwan
  spells the Traditional way (for example 这 for 這). Characters that Taiwan
  also writes in their own right (后, 里, 并, 么, 着, 干, 只, 台) are left out.
  The table is far from complete: the count of answers using one is a lower
  bound on Simplified answers, and finding none is not proof of Traditional
  Chinese. Its definition and counts stay as they are (`no_simplified`).
- The wide table (#25, 2026-12-05): the Simplified-only characters derived from
  OpenCC's dictionaries by scripts/build-zh-tables.py, in zh/simplified.tsv,
  whose header gives the rule, the source version, and what was left out.
- Mainland terms: words of mainland usage written in either script (數據 or
  数据), from OpenCC's TWPhrases.txt and a hand-written list (zh/mainland_terms.tsv),
  each clear or disputed (Taiwan also uses it in some sense). The text is
  normalized to Taiwan's Traditional forms (zh/traditional.tsv) and scanned
  left to right, longest term first, so a Taiwan word such as 數字 or 強調
  (a blocker) holds its characters and a term across the word boundary (字段,
  調用) is not found. Without word segmentation this still misreads some
  boundaries; the per-question lists are there to be read.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from onprem_llm_evals.rag.prompt import CODE

CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
LATIN_WORD = re.compile(r"[A-Za-z]+")

# Simplified character, then its Traditional form, as pairs.
_PAIRS = (
    "这這个個们們为為时時实實来來对對说說会會过過发發现現动動应應关關进進数數据據组組选選项項设設"
    "认認让讓还還吗嗎样樣从從务務问問题題间間开開无無两兩经經结結构構类類别別处處统統观觀视視图圖"
    "层層级級简簡单單标標录錄载載输輸传傳递遞储儲机機环環线線响響调調试試错錯误誤证證读讀写寫删刪"
    "码碼执執节節点點页頁显顯属屬状狀态態变變参參获獲该該将將当當与與门門东東车車长長见見气氣头頭"
    "万萬业業习習乐樂书書买買亲親产產体體计計订訂论論访訪评評词詞译譯话話语語请請谁誰谈談资資购購"
    "运運远遠钟鐘链鏈键鍵锁鎖闭閉队隊阶階际際难難须須顺順预預领領风風验驗纪紀约約纳納纯純练練细細"
    "终終绑綁给給络絡绝絕继繼续續维維缓緩编編缩縮网網职職联聯脑腦号號启啟员員国國块塊坏壞场場声聲"
    "备備宝寶宽寬导導尽盡岁歲币幣师師带帶帮幫广廣废廢异異张張弹彈归歸彻徹总總恶惡惯慣扩擴扫掃护護"
    "报報担擔拟擬择擇换換损損携攜断斷旧舊晓曉术術杂雜权權条條极極树樹档檔检檢欢歡毕畢汇匯没沒测測"
    "济濟浏瀏滚滾满滿灵靈热熱烦煩爱愛独獨电電画畫畅暢盖蓋监監确確种種积積称稱稳穩签簽紧緊"
)
SIMPLIFIED_ONLY = dict(zip(_PAIRS[0::2], _PAIRS[1::2]))

TABLES = Path(__file__).parent / "zh"
CLEAR, DISPUTED, BLOCKER = "clear", "disputed", "blocker"


def _rows(name: str) -> list[list[str]]:
    lines = (TABLES / name).read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines if line and not line.startswith("#")]


SIMPLIFIED_WIDE = {s: t for s, t in _rows("simplified.tsv")}
_TO_TAIWAN = {c: t for c, t in _rows("traditional.tsv")}


@dataclass(frozen=True)
class Term:
    taiwan: str
    label: str
    source: str


TERMS = {key: Term(taiwan, label, source) for key, taiwan, label, source in _rows("mainland_terms.tsv")}
_LONGEST = max(map(len, TERMS))


@dataclass(frozen=True)
class Found:
    written: str  # as in the answer
    term: str  # the table's key, in Taiwan's forms
    taiwan: str
    label: str


def describe_tables() -> dict[str, dict[str, object]]:
    """Each table's file, size, and SHA-256, for a run record's `workload.scoring`."""
    def entry(name: str, size: int, **extra: object) -> dict[str, object]:
        data = (TABLES / name).read_bytes()
        return {"file": f"rag/zh/{name}", "size": size, "sha256": hashlib.sha256(data).hexdigest(), **extra}
    labels = {label: sum(1 for t in TERMS.values() if t.label == label) for label in (CLEAR, DISPUTED, BLOCKER)}
    return {
        "simplified_wide": entry("simplified.tsv", len(SIMPLIFIED_WIDE), source="OpenCC ver.1.4.2"),
        "traditional": entry("traditional.tsv", len(_TO_TAIWAN), source="OpenCC ver.1.4.2"),
        "mainland_terms": entry("mainland_terms.tsv", len(TERMS), source="OpenCC ver.1.4.2 TWPhrases.txt and added",
                                labels=labels),
    }


def _prose(text: str) -> str:
    return CODE.sub(" ", text)


def counts(text: str) -> tuple[int, int]:
    """CJK characters and Latin words outside code."""
    prose = _prose(text)
    return len(CJK.findall(prose)), len(LATIN_WORD.findall(prose))


def is_chinese(text: str) -> bool:
    cjk, words = counts(text)
    return cjk > 0 and cjk >= words


def simplified_only(text: str) -> list[str]:
    """The table's Simplified-only characters the text uses outside code, each once, in order."""
    return list(dict.fromkeys(c for c in _prose(text) if c in SIMPLIFIED_ONLY))


def simplified_wide(text: str) -> list[str]:
    """The wide table's characters the text uses outside code, each once, in order."""
    return list(dict.fromkeys(c for c in _prose(text) if c in SIMPLIFIED_WIDE))


def mainland_terms(text: str) -> list[Found]:
    """Clear and disputed mainland terms outside code, each term once, in order of first use."""
    prose = _prose(text)
    normal = "".join(_TO_TAIWAN.get(c, c) for c in prose)
    found: dict[str, Found] = {}
    i = 0
    while i < len(normal):
        for size in range(min(_LONGEST, len(normal) - i), 1, -1):
            term = TERMS.get(normal[i:i + size])
            if term:
                if term.label != BLOCKER and normal[i:i + size] not in found:
                    found[normal[i:i + size]] = Found(prose[i:i + size], normal[i:i + size], term.taiwan, term.label)
                i += size
                break
        else:
            i += 1
    return list(found.values())
