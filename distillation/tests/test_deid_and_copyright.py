"""De-identification rules and the Stage 5 leak audit. All names and numbers are invented."""

from __future__ import annotations

import json
import unicodedata

import pytest

from distillation.deidentify import Deidentifier
from distillation.schemas.distilled import MathPronunciationEntry, StyleCard
from distillation.schemas.extraction import RejectedItem
from distillation.tests.test_sympy_verification_gate import claim, problem, run_stage

TERMS = ["Nguyễn Văn Tèo", "Tèo", "Học Viện Sao Chổi"]
DEID = Deidentifier(TERMS)


@pytest.mark.parametrize(
    "text",
    [
        "thầy Nguyễn Văn Tèo giảng",
        "THẦY NGUYỄN VĂN TÈO",
        "nguyen van teo",
        unicodedata.normalize("NFD", "thầy Tèo đây"),
        "T\u200bè\u200bo nói",
        "T.è.o nói",
        "N g u y ễ n  V ă n  T è o",
        "@nguyenvanteo2k",
        "card_teo_01",
        "hocviensaochoi",
        r"\text{Học viện Sao Chổi} x^2 = 1",
    ],
)
def test_names_are_replaced_in_every_spelling(text: str) -> None:
    assert "name" in DEID.leaks(text)
    cleaned = DEID.scrub_names(text)
    assert "name" not in DEID.leaks(cleaned)
    assert DEID.leaks(DEID.redact(text)) == set()


@pytest.mark.parametrize(
    "text",
    [
        "gọi 0912345678 nhé", "0912 345 678", "0912.345.678", "09-12-34-56-78", "+84 912 345 678",
        "+84912345678", "(+84) 912 345 678", "0084912345678", "0 9 1 2 3 4 5 6 7 8", "0912,345,678",
        "09\u200b12345678", "０９１２３４５６７８", "024 3812 3456",
        "không chín một hai ba bốn năm sáu bảy tám",
        "Không chín, một hai, ba 4 năm sáu bảy tám nhé",
        "xem https://vidu.example/a", "www.vidu.vn", "vidu.com", "vidu chấm com", "a.b@vidu.org", "teobeo@gmail",
        "nhắn Zalo thầy", "z.a.l.o", "z a l o", "Facebook cá nhân", "face book", "fb.com/abc", "fb thầy", "t.me/abc",
        "kênh Telegram", "nhập mã TOAN50", "mã giảm giá", "voucher", "khóa này 500k", "chỉ 500k thôi", "học phí 1 triệu 2",
        "1tr2 một tháng", "một triệu hai", "khóa giá 1.200.000", "đăng ký khóa luyện đề 500k", "đăng ký ngay", "inbox page", "mua sách của thầy",
        "nhớ bấm chuông",
        "liên hệ 1900 1234", "gọi 1900.1234", "tổng đài: 1800-1234", "1900 12 34 56", "gọi ngay 19001234",
        "ib page để nhận tài liệu", "follow page giúp thầy", "tham gia nhóm kín của lớp", "quét mã QR để vào lớp",
        "join group nhé", "theo dõi kênh của thầy", "vào nhóm chat lớp mình", "bấm vào link bên dưới", "xem trên page",
        "0.912.345.678", "gọi 0.912345678 nhé", "(0.912345678)", "sđt = 0.912345678", "liên hệ - 0.912345678",
        "x = 0.912 345 678", "khóa học đang giảm 50%",
    ],
)  # fmt: skip
def test_contacts_prices_and_ads_are_found_and_redacted(text: str) -> None:
    for variant in (text, unicodedata.normalize("NFD", text), text.upper()):
        assert DEID.leaks(variant) - {"name"}, variant
        assert DEID.leaks(DEID.redact(variant)) == set()


@pytest.mark.parametrize(
    "text",
    [
        "0,912 s", "x = 0912", "3.10^8 m/s", "10**8 + 0.912", "1,2 tấn", "96 m", "R = 10k\\Omega", "x = 30k + 1",
        r"\frac{-b \pm \sqrt{\Delta}}{2a}", r"x = \frac{\pi}{2} + k2\pi", r"\tan x = 1", "a_n = a_1 + (n-1)d",
        "đóng khóa K thì dòng điện giảm 50%", "ký hiệu khoa học 1,6.10^{-19} C", "áp dụng ma sát trượt",
        "FB = FC và FB song song AC", "mối liên hệ giữa v và t", "a cộng b bằng hai", "x bằng hai hoặc x bằng ba",
        "gọi số đó là n",
        "Liên hệ giữa v và a", "Nhóm các hạng tử lại", "Kênh sóng truyền", "Quét diện tích", "Gọi số đó là x",
        "Năm 1900 dân số là 1234", "Đăng ký hiệu là v", "đang ký hiệu ở đề là v", "giai đoạn 1900-1945", "1900.1234 m",
        "x = 0.333333333", "v_max = 0.912345678", "0.333333333*x + 1", "1 - 0.333333333 > 0", "sin(0.333333333)",
        "nhân vào nhóm thứ nhất", "theo dõi kênh truyền", "5 bạn tham gia nhóm A", "xem hình, IB = IC", "lực giữ cho vật cân bằng", "Chị Lan gửi 100 triệu đồng, lãi 5%", "S = {0; 3; 5; 7; 9; 11; 13; 15}", "0, 3, 5, 7, 9, 11, 13, 15",
        "solveset(x**2 - 5*x + 6, x, S.Reals) == FiniteSet(2, 3)", "claim_0912345678123456",
    ],
)  # fmt: skip
def test_math_and_physics_text_is_untouched(text: str) -> None:
    assert DEID.leaks(text) == set()
    assert DEID.scrub_names(text) == text
    assert DEID.redact(text) == text
    assert Deidentifier(["Trần Tân"]).scrub_names(text) == text


def test_short_name_keeps_latex_command() -> None:
    assert Deidentifier(["Tân"]).scrub_names(r"\tan x") == r"\tan x"


def test_name_split_over_fields_and_dict_keys() -> None:
    assert DEID.leaks({"tone": ["Học Viện", "Sao Chổi"]}) == {"name"}
    assert "Tèo" not in json.dumps(DEID.scrub_names({"lời Tèo": [{"Tèo": "x"}]}), ensure_ascii=False)


def card(card_id: str, template: str, tone: str = "vui") -> StyleCard:
    return StyleCard(
        card_id=card_id, fsm_state="TRAP_WARNING", subject="Toán", topic_tag="pt", trigger_situation="bẫy",
        pedagogical_move="hỏi ngược", rewritten_templates=["Khoan đã", template], max_words_recommended=20,
        tone_tags=[tone],
    )  # fmt: skip


def test_stage_output_and_quarantine_hold_no_identity(tmp_path) -> None:
    secret_problem = problem("p_ok")
    secret_problem.problem.trap_explanation = "Thầy Tèo hay hỏi chỗ này"
    output, quarantine = run_stage(
        tmp_path,
        forbidden_terms=TERMS,
        style_cards=[
            card("card_teo", "Theo thầy Tèo thì cẩn thận", tone="Tèo"),
            card("ad", "Đăng ký khóa luyện đề 500k nhé"),
            card("phone", "Gọi không chín một hai ba bốn năm sáu bảy tám"),
        ],
        claims=[claim("c1", 1, "2*3 == 7", latex=r"\text{Thầy Tèo 0912 345 678} 2.3=7")],
        pronunciations=[
            MathPronunciationEntry(latex_pattern="v_0", spoken_vi="vê không", domain="physics", example_context=text)
            for text in ("v_0 là vận tốc đầu", "xem facebook của thầy")
        ],
        problems=[secret_problem],
        rejected=[
            RejectedItem(
                item_id="r_teo", item_type="llm_output", stage="s4_extract_pedagogy", reason="Tèo đọc số",
                payload={"Tèo": ["zalo 0912345678", {"phone": 912345678}], "verified": False},
            )
        ],
    )  # fmt: skip
    assert len(output.style_cards) == len(output.pronunciations) == len(output.problems) == 1
    assert output.style_cards[0].rewritten_templates == ["Khoan đã", "Theo giáo viên thì cẩn thận"]
    assert output.problems[0].trap_explanation == "giáo viên hay hỏi chỗ này"
    assert output.claims == []
    assert len(quarantine["rejected"]) == output.rejected_count == 5
    for document in (output.model_dump(mode="json"), quarantine):
        assert DEID.leaks(document) == set()
        text = json.dumps(document, ensure_ascii=False).lower()
        assert not any(bad in text for bad in ("tèo", "teo", "912", "zalo", "facebook", "500k"))


def test_name_inside_formula_drops_the_asset(tmp_path) -> None:
    output, _ = run_stage(
        tmp_path, forbidden_terms=TERMS, claims=[claim("c1", 1, "2*3 == 6", latex="v_{Tèo} = 6 m")]
    )
    assert output.claims == []
