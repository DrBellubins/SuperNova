#!/usr/bin/env python3
"""Generate the Phase 10.1 text corpus (Docs/golden/text/).

The corpus is what the tokenizer gate is run on (`Tools/text-check.py`): text whose token ids the
reference tokenizer is known to get right, chosen to reach every branch of the Qwen3.5
pre-tokenizer and every corner of the byte-space <-> byte mapping. It is generated once, checked
in, and then frozen — regenerate only with the deliberate intention of changing the gate, and expect
every later phase to be re-measured if you do.

Categories, and what each one is there to catch:

  ascii-prose     contractions, quotes, capitalisation, punctuation runs
  cjk             Han/Kana/Hangul: single-token CJK vs the byte fallback
  emoji           ZWJ sequences, variation selectors, flags (symbols are in no Unicode class)
  code            indentation, tabs, operators, comment markers, backslashes
  digits          digit runs one codepoint at a time, separators, signs, exponents
  whitespace      tabs, space runs, CR/LF/CRLF, NBSP, U+2028, vertical tab, trailing spaces
  marks           combining marks (decomposed forms), Devanagari, Arabic, Hebrew, Thai
  control         C0/C1 controls, private use, unassigned, box drawing, math, long runs
  specials        the checkpoint's own special pieces inside text (the parse_special path)

  python3 Tools/gen-text-corpus.py > /dev/null   # rewrites the corpus in place
"""
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "Docs", "golden", "text")

# --------------------------------------------------------------------------------------------
SEEDS = {}

SEEDS["ascii-prose"] = [
    "The quick brown fox jumps over the lazy dog.",
    "It's a trap — but don't you think it's worth it?",
    "\"Quoted speech,\" she said, 'and single quotes too.'",
    "Couldn't've, wouldn't've, should've — and I'll'm d'm",
    "Email me at user.name+tag@sub.example.co.uk, or call (0123) 456-7890.",
    "Dear all,\n\nBest regards,\n-- the management",
    "The 2019 report (rev. 3, cf. §4.2) says: \"see below\".",
    "Well... maybe?! Yes?? No!! Perhaps--no, wait.",
    "Mixed CASE and MiXeD CaPs and UPPERCASE ACRONYMS (NASA, FAQ, OK).",
    "Hyper-linked text, semi-colons; colons: and a trailing space ",
    "Apostrophes in names: O'Brien, d'Artagnan, l'Hôpital, 'Alī",
    "The file C:\\Users\\name\\Desktop\\a.txt is 1.5 MB (approx.).",
    "He said \"it's\" then 'won't' then \"we'll see\", ok?",
    "Bullet:\t- one\n\t- two\n\t- three",
    "No, no, no: the answer is no; nothing else. (No.)",
    "Parenthetical (nested (deep (deeper)) markers) and [brackets {braces}].",
    "An ellipsis… and an honest-to-goodness em-dash—plus a hyphen-",
    "Re: your Fwd: Fwd: message #12345 [SPAM] (2025-01-02 03:04:05 +0000)",
]

SEEDS["cjk"] = [
    "你好，世界。今天天气很好，我们一起去吃饭吧。",
    "自然语言处理的核心是自回归模型，它逐字生成文本。",
    "日本語のテキストのトークン化は複雑です。",
    "こんにちは世界。これはテストです。",
    "한국어 텍스트는 한글 음절로 토큰화됩니다.",
    "简体繁體混雜：國語與粵語的用字不同。",
    "机器学习、深度学习与强化学习的区别是什么？",
    "一二三四五六七八九十百千万亿零。",
    "《红楼梦》第一回：此开卷第一回也。",
    "人工智能（Artificial Intelligence，AI）是一门交叉学科。",
    "中文里混 English 和 12345 的时候，边界在哪里？",
    "标点符号：逗号、句号；问号？感叹号！引号「」『』。",
    "漢字カナ混在テスト：コンピュータ、システム、AI。",
    "全角ＡＢＣ１２３４与半角ABC1234的比较。",
    "我们的目标是：让每一个模型都能在 8 GB 显存里跑起来。",
]

SEEDS["emoji"] = [
    "😀 😁 😂 🤣 😃 😄 😅 😆 😉 😊",
    "👨‍👩‍👧‍👦 family, 👩🏽‍💻 computer, 🏳️‍🌈 flag",
    "flags: 🇨🇳 🇯🇵 🇰🇷 🇺🇸 🇩🇪 🇫🇷 🇬🇧 🇧🇷",
    "skin tones: 👋🏻 👋🏼 👋🏽 👋🏾 👋🏿",
    "☕ ☂ ☃ ★ ☆ ♟ ♞ ⚡ ✨ ❌ ⚠️",
    "with variation selectors: ❤️ ❤︎ ✨ ✨ vs ✨",
    "keycaps: 1️⃣ 2️⃣ 3️⃣ #️⃣ *️⃣",
    "🐧🦊🐼🦉🐝🦖🐙🦑🦐🦀",
    "emoji in a sentence: the model is 9B 🧠 and it runs on 🟠 hardware.",
    "mixed scripts + emoji: 你好 😀 مرحبا שלום こんにちは",
]

SEEDS["code"] = [
    "def f(x):\n    return x ** 2 + 1  # quadratic",
    "fn main() -> Result<(), Box<dyn Error>> {\n    Ok(())\n}",
    "SELECT a, b FROM t WHERE x >= 1 AND y != 2 ORDER BY z DESC LIMIT 10;",
    "if (a && !b) || (c || d) { e ^= f; g <<= 3; } // bitwise soup",
    "x = [1, 2, 3]; y = {k: v for k, v in x if k}; z = (1,)",
    "#include <stdio.h>\nint main(void){printf(\"%d\\n\",42);return 0;}",
    "\t\t<Tab indented>    <four spaces>  <two spaces>",
    "git diff --stat HEAD~1..HEAD -- '*.rs' | awk '{print $1}' > stats.txt",
    "docker run -d --gpus all -p 8080:8080 --name sn registry.example/img:tag",
    "let s = \"escaped \\\" quote, backslash \\\\, tab \\t, newline \\n\";",
    "0xFF 0b1010 0o777 1e10 1E-10 .5 5. 0xdead_beef",
    "<html><body class=\"x\">&amp;&lt;&gt;&#39;</body></html>",
    "a || b && !c | d ^ e & f >> g << h",
    "ERROR 2026-11-28T16:56:48Z [sn] kernel 'sn_gemv_q4_k' not found in image",
    "WARNING: unexpected token id -1 at position 12 (pos 12 -> 11751)",
]

SEEDS["digits"] = [
    "0123456789 9876543210 0000000000 1111111111",
    "3.14159265358979 2.71828182845904 1.41421356237309",
    "1,000,000 1.000.000 1 000 000 1_000_000",
    "-42 +42 -0 +0 -0.0 0.000",
    "$1,234.56 €78,90 ￡12 £0.5 ¥1000 ₹50",
    "2026-11-28T16:56:48.123456789+09:00",
    "1e10 1E+10 1e-10 1.0e10 .5e5 2e-3 0e0",
    "12:34:56 12.34 pm 3h30m 45s 1h2m3s",
    "10% 99.9% 0.01% +-5% ~10%",
    "11111111111111111111111111111111111111111111111111",
    "0.30000000000000004 0.1+0.2 1/3 2/4 3/6",
    "version 1.2.3-alpha.4 build 20261128.165648",
    "1234567890123456789012345678901234567890",
    "١٢٣٤٥٦٧٨٩٠ Arabic-Indic digits",
    "๑๒๓๔๕๖๗๘๙ Thai digits",
    "½ ⅓ ⅔ ⅛ Ⅶ XIV MMXXVI",
    "０１２３４５６７８９ fullwidth digits",
]

SEEDS["whitespace"] = [
    "leading and trailing spaces   ",
    "   leading spaces",
    "double  space  run   triple\ttab",
    "tabs\tand\tmore\ttabs\t",
    "line1\nline2\nline3\n",
    "cr\r\nlf\rcr-only",
    "vertical taband form feed\f",
    "nbsp and narrow nbsp and thin space ",
    "line separator  and paragraph separator  ",
    "\n\n\nmany blank lines\n\n\n",
    "   \n   \t   \n   ",
    "space before newline \n",
    "\ttab at start and end\t",
    "ideographic space　between　characters",
    "ogham space   and braille pattern ⠀",
    "zero width ",
    "a\n \nb\n",
    "trailing newline at eof\n",
]

SEEDS["marks"] = [
    "é é é vs é (NFD vs NFC)",
    "à è ù î ï û ç œ æ ß ñ ¿ ¡",
    "Tiếng Việt: Tiếng Việt Nam",
    "Čáčky žůčkgggř, Ďđľŕşť — Slovak/Czech",
    "Türkçe: ğüşıöç İI ı Ǧ",
    "हिन्दी: नमस्ते दुनिया, कंप्यूटर विज्ञान",
    "العربية: مرحبا بالعالم، الذكاء الاصطناعي",
    "עברית: שלום עולם, בינה מלאכותית",
    "ไทย: สวัสดีชาวโลก",
    "한국어 자모: ㅏ ㅓ ㅏㅏ ㅂㅏ",
    "combining stack: a" + "\u0301" * 4 + " b" + "\u0327" + "\u0301",
    "devanagari matras: का कि कु कें को",
    "cyrillic: Привет, мир! Как дела?",
    "greek: Γειά σου κόσμε, καλή μέρα",
    "tailings: ",
]

SEEDS["control"] = [
    "nul\x01x01\x02x02\x07bell\x0bx0b",
    "esc\x1b[31mred\x1b[0m and \x1b[1mbold\x1b[0m",
    "c1 controls \x85\x9f\xa0 (NEL, APC, NBSP)",
    "private use: \ue000\ue001\uf8ff\U000e0001",
    "unassigned: \u0378\u0379\u5fff\U000ffffe",
    "box drawing: ┌─┬┐│ ├─┼┤└─┴┘█▓▒░",
    "math: ∑∏∫∂∇√∛∞≈≠≤≥±×÷∈∉⊂⊃∪∩",
    "arrows: ←↑→↓↔↕↖↗↘↙⇒⇐⇔",
    "long run of one letter: " + "a" * 90,
    "long run of digits: " + "7" * 60,
    "long run of punctuation: " + "!?" * 40,
    "long run of spaces:" + " " * 50,
    "surrogate-ish pairs: 😀𝕒𝕓",
    "replacement: \ufffd and \ufffd\ufffd",
    "bidi marks: ‮reverse‬ and ‎embed‪ right",
    "byte-at-a-time: " + "".join(chr(0x100 + i) for i in range(0, 30)),
    "everything on one line",
]

SEEDS["specials"] = [
    "<|im_start|>user\nhello<|im_end|>",
    "<|im_end|> and again <|im_end|>",
    "text with <tool_call> inside </tool_call> it",
    "<think>reasoning</think> answer",
    "<tool_response>result</tool_response>",
    "<|endoftext|>",
    "<|im_start|>",  # a bare special
    "not special: < | im_start | > or <| im_start |>",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "nested-looking: <<|im_start|>>",
    "<|fim_prefix|>a<|fim_middle|>b<|fim_suffix|>",
    "<tool_call> and <|im_start|> mixed",
]


def emit(name, lines):
    path = os.path.join(OUT, name + ".txt")
    body = "\n".join(lines) + "\n"
    with open(path, "wb") as f:
        f.write(body.encode("utf-8"))
    return len(lines), len(body)


def main():
    os.makedirs(OUT, exist_ok=True)
    total_lines = 0
    for name, lines in SEEDS.items():
        n, nbytes = emit(name, lines)
        total_lines += n
        print("%-18s %3d lines %6d bytes" % (name + ".txt", n, nbytes))

    # A deterministic mix of every category: boundaries between scripts, classes and specials are
    # where a pre-tokenizer breaks, and no single-category file reaches them.
    import random

    rng = random.Random(0x5EED_9B7E)
    flat = [(name, line) for name, lines in SEEDS.items() for line in lines]
    mixed = []
    for _ in range(90):
        (na, a), (nb, b) = rng.sample(flat, 2)
        joiner = rng.choice([" ", "\t", " | ", " / ", "\n", "", " — ", "（", "  "])
        mixed.append(a + joiner + b)
    n, nbytes = emit("mixed", mixed)
    total_lines += n
    print("%-18s %3d lines %6d bytes" % ("mixed.txt", n, nbytes))
    print("total %d lines in %d files" % (total_lines, len(SEEDS) + 1))


main()
