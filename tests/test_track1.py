import math

import pandas as pd
import pytest

from pipeline.layer2_label.track1_hoax.claimed_false import false_claims, is_false_rating
from pipeline.layer2_label.track1_hoax.google_fact_check import derive_queries, first_retrieval
from pipeline.layer2_label.track1_hoax.turnbackhoax import split_title


@pytest.mark.parametrize(
    ("rating", "expected"),
    [
        ("Salah", True),
        ("Keliru", True),
        ("Menyesatkan", True),
        ("False dan misleading", True),
        ("Hasil Kecerdasan Buatan (AI)", True),
        ("PENIPUAN", True),
        ("FITNAH", True),
        ("DISINFOMASI", True),
        ("KONTEN YANG DIMANIPULASI", True),
        ("SCAM", True),
        ("PARODI", False),
        ("Benar", False),
        ("Sebagian benar", False),
        ("Satire", False),
        ("Missing context", False),
        ("Belum ada bukti", False),
        (math.nan, False),
    ],
)
def test_is_false_rating(rating, expected):
    assert is_false_rating(rating) == expected


def test_source_without_rating_counts_every_claim_false():
    rated = pd.DataFrame(
        {"claim_text": ["a", "b"], "source_url": ["u1", "u2"], "textual_rating": ["Salah", "Benar"]}
    )
    hoaxes_only = pd.DataFrame({"claim_text": ["c"], "source_url": ["u3"]})
    assert false_claims((rated, hoaxes_only))["claim_text"].tolist() == ["a", "c"]


def test_derived_queries_rank_wave_pairs_first_and_count_copies_once():
    def unique_word(i):
        return "kata" + "".join(chr(97 + digit) for digit in divmod(i, 26))

    def posts(texts, day):
        return pd.DataFrame({"full_text": texts, "created_at": pd.Timestamp(day, tz="UTC")})

    august = [f"rumah sahroni {unique_word(i)}" for i in range(30)] + [f"harga beras {unique_word(i)}" for i in range(30)]
    september = [f"harga beras {unique_word(i + 30)}" for i in range(30)]
    copies = ["ojol dilindas"] * 50  # one text posted 50 times: below the distinct-text minimum
    queries = derive_queries(pd.concat([posts(august + copies, "2025-08-20"), posts(september, "2025-09-20")]))
    assert queries == ["rumah sahroni", "harga beras"]


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("[SALAH] Gibran Ditangkap KPK", ("SALAH", "Gibran Ditangkap KPK")),
        ("[Salah] Klaim", ("SALAH", "Klaim")),
        ("(HOAX + HASUT): Klaim", ("HOAX + HASUT", "Klaim")),
        ("\u200b[PARODI] Klaim", ("PARODI", "Klaim")),
        ("[BELUM TERBUKTI] Klaim", ("BELUM TERBUKTI", "Klaim")),
        ("PENIPUAN] Tautan Bantuan", ("PENIPUAN", "Tautan Bantuan")),
        ("[SALAH} Klaim", ("SALAH", "Klaim")),
        ("[SALAH Purbaya Sebut MBG", ("SALAH", "Purbaya Sebut MBG")),
        ("HOAX: Klaim", ("HOAX", "Klaim")),
        ("Megawati : Jangan Bongkar", (None, "Megawati : Jangan Bongkar")),
        ("Bantah Hoaks, Kominfo Bicara", (None, "Bantah Hoaks, Kominfo Bicara")),
    ],
)
def test_split_title_separates_label_from_claim(title, expected):
    assert split_title(title) == expected


def test_first_retrieval_keeps_queries_before_sites():
    claims = pd.DataFrame(
        {
            "source_url": ["u1", "u1", "u1", "u2", "u2", "u3"],
            "claim_text": ["a", "a", "a", "b", "b", "c"],
            "query": ["site:tirto.id", "harga beras", "rumah sahroni", "site:tirto.id", "site:periksafakta.afp.com", "harga beras"],
        }
    )
    paths = ["rumah sahroni", "harga beras", "site:periksafakta.afp.com", "site:tirto.id"]
    kept = first_retrieval(claims, paths)
    assert kept["query"].tolist() == ["rumah sahroni", "site:periksafakta.afp.com", "harga beras"]
    with pytest.raises(ValueError):
        first_retrieval(claims, paths[:2])
