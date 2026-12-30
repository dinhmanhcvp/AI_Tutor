"""Unit tests for VietnameseMathTTSNormalizer (Section 6.1: >= 25 Vietnamese Math/Physics cases)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.timeline import TimelineBlock
from app.tools.math_tts_normalizer import normalize_vietnamese_math_tts

RAW_LATEX_CHARS = ("\\", "$", "^", "{", "}", "_")


def assert_zero_raw_latex(output: str) -> None:
    assert output, "Normalized TTS output must not be empty"
    for forbidden in RAW_LATEX_CHARS:
        assert forbidden not in output, f"Raw LaTeX char {forbidden!r} leaked in: {output!r}"


@pytest.mark.parametrize(
    ("raw_input", "expected_substrings"),
    [
        # 1-5: Powers & variables
        ("x^2", ["ích bình phương"]),
        ("x^3", ["ích mũ ba"]),
        ("x^n", ["ích mũ n"]),
        ("(x - 2)^2", ["mở ngoặc", "ích trừ hai", "đóng ngoặc tất cả bình phương"]),
        ("x^{2n + 1}", ["ích mũ", "hai n cộng một"]),
        # 6-10: Radicals & fractions
        (r"\sqrt{2x-1}", ["căn bậc hai của hai ích trừ một"]),
        (r"\sqrt[3]{x + 8}", ["căn bậc ba của ích cộng tám"]),
        (r"\frac{a}{b}", ["a trên b"]),
        (r"\frac{3}{4}", ["ba phần tư"]),
        (r"\frac{\sqrt{2x - 1}}{x^2 + 1}", ["căn bậc hai của hai ích trừ một", "trên", "ích bình phương cộng một"]),
        # 11-16: Relations & logical arrows
        (r"x \ge 2", ["ích lớn hơn hoặc bằng hai"]),
        (r"m \le -2", ["m nhỏ hơn hoặc bằng âm hai"]),
        (r"x \ne \pm 2", ["ích khác cộng trừ hai"]),
        (r"x - 2 \ge 0 \Leftrightarrow x \ge 2", ["ích trừ hai lớn hơn hoặc bằng không", "tương đương", "ích lớn hơn hoặc bằng hai"]),
        (r"m = 0 \Rightarrow 4 > 0", ["m bằng không", "suy ra", "bốn lớn hơn không"]),
        (r"x \to +\infty", ["ích tiến tới dương vô cùng"]),
        # 17-22: Subscripts, Vieta, Discriminant, Absolute value, Sets
        (r"x_1^2 + x_2^2 = 16", ["ích một bình phương cộng ích hai bình phương bằng mười sáu"]),
        (r"\Delta' = b'^2 - ac", ["đen ta phẩy"]),
        (r"|x - 3| = 3 - x", ["trị tuyệt đối của ích trừ ba", "bằng ba trừ ích"]),
        (r"\forall x \in \mathbb{R}", ["với mọi ích thuộc tập số thực"]),
        (r"m \in \mathbb{Z}", ["m thuộc tập số nguyên"]),
        (r"S = \{0; 1; 2; 3\}", ["tập hợp gồm không, một, hai, ba"]),
        # 23-28: Physics units & Greek letters
        (r"g = 9.8 m/s^2", ["chín phẩy tám", "mét trên giây bình phương"]),
        (r"v = 54 km/h", ["năm mươi bốn", "ki lô mét trên giờ"]),
        (r"R = 100 \Omega", ["một trăm", "ôm"]),
        (r"t = 25^\circ\text{C}", ["hai mươi lăm", "độ C"]),
        (r"f = 50 Hz", ["năm mươi", "héc"]),
        (r"C = 10 \mu\text{F}", ["mười", "mi cờ rô pha ra"]),
        # 29-30: Mixed prose + Vietnamese hyphenated names + cases environment
        (
            r"Áp dụng hệ thức Vi-ét cho phương trình $x^2 - 6x + 5 = 0$ ta có:",
            ["Vi-ét", "ích bình phương trừ sáu ích cộng năm bằng không"],
        ),
        (
            r"\begin{cases} m > 0 \\ \Delta' < 0 \end{cases}",
            ["hệ gồm", "m lớn hơn không", "đen ta phẩy nhỏ hơn không"],
        ),
    ],
)
def test_vietnamese_math_and_physics_tts_cases(
    raw_input: str,
    expected_substrings: list[str],
) -> None:
    spoken = normalize_vietnamese_math_tts(raw_input)
    assert_zero_raw_latex(spoken)
    for expected in expected_substrings:
        assert expected in spoken, f"Expected {expected!r} inside {spoken!r} (from {raw_input!r})"


def test_malformed_user_latex_never_leaks_raw_symbols() -> None:
    dirty = r"Thầy ơi $\frac{\sqrt{x^2 + 1}{x_1}$ với \unknowncmd{a^b} là sao ạ? $$$"
    spoken = normalize_vietnamese_math_tts(dirty)
    assert_zero_raw_latex(spoken)


def test_timeline_block_schema_rejects_unnormalized_tts_text() -> None:
    with pytest.raises(ValidationError):
        TimelineBlock(
            block_id="blk_bad",
            state="STEP_BY_STEP_SOLUTION",
            display_text="Ta có $x^2 = 4$",
            tts_text="Ta có $x^2 = 4$",
            audio_url="/media/tts/blk_bad.mp3",
            duration_ms=2500,
        )

# ---------------------------------------------------------------------------
# core-p1-fix: adversarial regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_input", "expected_exact_or_substrings"),
    [
        (r"\Delta = b^2-4ac", ["đen ta bằng b bình phương trừ bốn a c"]),
        (r"x^2-4", ["ích bình phương trừ bốn"]),
        (r"x_1-x_2", ["ích một trừ ích hai"]),
        ("3,5 kg", ["ba phẩy năm ki lô gam"]),
        ("v = 2,25 m/s", ["hai phẩy hai mươi lăm", "mét trên giây"]),
        ("x = 1, 2", ["ích bằng một, hai"]),
        ("x = 1,2,3", ["một, hai, ba"]),
        ("Hai nghiệm x = 3, 4 nhé", ["ba, bốn"]),
        (r"\overrightarrow{AB}\perp\vec{u}", ["véc tơ AB vuông góc với véc tơ u"]),
        (r"AB \parallel CD", ["AB song song với CD"]),
        (r"\widehat{ABC} = 60^\circ", ["góc ABC bằng sáu mươi độ"]),
        (r"\triangle ABC \sim \triangle DEF", ["tam giác ABC đồng dạng tam giác DEF"]),
        (r"\vec{F} = m\vec{a}", ["véc tơ F bằng m véc tơ a"]),
        (r"\vec u", ["véc tơ u"]),
        (r"\overline{v} = 5", ["v ngang bằng năm"]),
        (r"\rho = 1000 kg/m^3", ["rô bằng một nghìn ki lô gam trên mét khối"]),
        ("S = 12 cm^2", ["mười hai xăng ti mét vuông"]),
        (r"p = 20\%", ["hai mươi phần trăm"]),
        (r"\unknowncmd{x}", ["ích"]),
        (r"\foo{a + 1} \barbaz", ["a cộng một"]),
        (r"3\,m", ["ba m"]),
    ],
)
def test_adversarial_normalizer_fixes(raw_input: str, expected_exact_or_substrings: list[str]) -> None:
    spoken = normalize_vietnamese_math_tts(raw_input)
    assert_zero_raw_latex(spoken)
    for expected in expected_exact_or_substrings:
        assert expected in spoken, f"Expected {expected!r} inside {spoken!r} (from {raw_input!r})"


@pytest.mark.parametrize(
    ("raw_input", "forbidden_word"),
    [
        (r"\unknowncmd{x}", "unknowncmd"),
        (r"\overrightarrow{AB}\perp\vec{u}", "overrightarrow"),
        (r"\overrightarrow{AB}\perp\vec{u}", "perp"),
        (r"\vec{u}", "vec"),
        (r"\madeupcommand{y} = 2", "madeupcommand"),
        (r"\displaystyle \sum_{i=1}^{n} i", "displaystyle"),
    ],
)
def test_latex_command_names_are_never_spoken(raw_input: str, forbidden_word: str) -> None:
    spoken = normalize_vietnamese_math_tts(raw_input)
    assert forbidden_word not in spoken
    assert_zero_raw_latex(spoken)


def test_list_comma_is_never_read_as_decimal_separator() -> None:
    for raw in ("x = 1, 2", "x = 1,2,3", "x = 5, 6, 7"):
        assert "phẩy" not in normalize_vietnamese_math_tts(raw), raw


def test_hyphenated_words_stay_intact() -> None:
    spoken = normalize_vietnamese_math_tts("Theo hệ thức Vi-ét và mini-game")
    assert "Vi-ét" in spoken and "mini-game" in spoken
