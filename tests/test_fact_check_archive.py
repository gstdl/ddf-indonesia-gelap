import pandas as pd
import pytest

from pipeline.fact_check_archive import (
    AFP_SITE,
    ARCHIVE_COLUMNS,
    GOOGLE_FACT_CHECK_PATH,
    KOMDIGI_PATH,
    TURNBACKHOAX_PATH,
    load_archive,
    media_form,
    mentions_ai,
)


def test_mentions_ai_positives():
    texts = pd.Series(
        [
            "video tersebut merupakan hasil rekayasa AI",
            "hasil manipulasi Kecerdasan Buatan",
            "suara buatan ARTIFICIAL INTELLIGENCE",
            "video itu merupakan deepfake",
            "hasil Deep Fake dari klip pidato",
            "alat pendeteksi kecerdasan artifisial",
            "dicek dengan Hive Moderation, probabilitas 99,9 persen",
            "Video buatan AI-generated",
        ]
    )
    assert mentions_ai(texts).tolist() == [True] * len(texts)


def test_mentions_ai_rejects_generic_edits_and_names():
    texts = pd.Series(
        [
            "gambar thumbnail merupakan hasil suntingan",
            "foto tersebut adalah hasil rekayasa digital",
            "hasil manipulasi digital semata",
            "Beras Sintetis Beracun dari Cina",
            "akun tersebut adalah akun kloning atau palsu",
            "teknologi CGI (Computer-Generated)",
            "penyakit Neurodegeneratif lainnya",
            "Wawancara dengan SAIFUL Mujani",
            "Kepala Dinas Ai Saadiyah Dwidaningsih",
            "",
        ]
    )
    assert mentions_ai(texts).tolist() == [False] * len(texts)


def test_media_form_first_form_in_order_wins():
    titles = pd.Series(
        [
            "[SALAH] Video Foto Jokowi",
            "[HOAKS] Gambar Tangkapan Layar Artikel",
            "[SALAH] Screenshot Percakapan",
            "[HOAKS] foto banjir",
            "[HOAKS] Gambar Pesawat",
            "[SALAH] Rekaman Suara Prabowo Bocor",
            "[SALAH] Audio Percakapan",
            "[SALAH] Perolehan Suara Paslon",
            "[SALAH] Fotografer Ditangkap",
        ]
    )
    assert media_form(titles).tolist() == [
        "video",
        "screenshot",
        "screenshot",
        "photo",
        "photo",
        "audio",
        "audio",
        "unspecified",
        "unspecified",
    ]


def test_load_archive_keeps_every_fact_check(tmp_path):
    def jakarta(day):
        return pd.Timestamp(day, tz="Asia/Jakarta")

    komdigi = pd.DataFrame(
        {
            "title": ["[HOAKS] B", "[HOAKS] A"],
            "claim_text": ["B", "A"],
            "explanation": ["", ""],
            "content": ["hasil rekayasa AI", "tidak benar"],
            "source_url": ["k/b", "k/a"],
            "published_at": [jakarta("2024-02-02 10:00"), jakarta("2023-01-01 09:00")],
            "komdigi_id": [2, 1],
        }
    )
    turnbackhoax = pd.DataFrame(
        {
            "title": ["[SALAH] C", "[PARODI] D", "E", "[PENIPUAN] F"],
            "claim_text": ["C", "D", "E", "F"],
            "textual_rating": ["SALAH", "PARODI", None, "PENIPUAN"],
            "source_url": ["t/c", "t/d", "t/e", "t/f"],
            "published_at": [jakarta("2024-02-02"), jakarta("2024-01-01"), jakarta("2024-01-01"), jakarta("2025-05-05")],
            "explanation": ["Video editan.", "", "", "konten buatan AI"],
        }
    )

    def utc(moment):
        return pd.Timestamp(moment, tz="UTC")

    google = pd.DataFrame(
        {
            "claim_text": ["G2", "G1", "G3", "G4", "G5", "G6"],
            "claimant": ["x"] * 6,
            "claim_date": [utc("2024-01-01")] * 6,
            "publisher_name": ["AFP Indonesia", "AFP Indonesia", "AFP Indonesia", "AFP Indonesia", "Tirto", "TBH"],
            "publisher_site": [AFP_SITE, AFP_SITE, AFP_SITE, AFP_SITE, "tirto.id", "turnbackhoax.id"],
            "source_url": ["a/g", "a/g", "a/g", "a/h", "x/i", "t/j"],
            "review_title": ["Video buatan AI", "Video buatan AI", "Video buatan AI", "Foto lama", "Tirto", "TBH"],
            "textual_rating": ["Salah", "Sesat", "Benar", "Benar", "Salah", "SALAH"],
            # 2024-03-03 20:00 UTC is 2024-03-04 03:00 in Jakarta.
            "published_at": [utc("2024-03-03 20:00")] * 3 + [utc("2024-04-04"), utc("2024-05-05"), utc("2024-06-06")],
            "query": ["site:periksafakta.afp.com"] * 4 + ["site:tirto.id", "q"],
        }
    )
    for path, table in [(KOMDIGI_PATH, komdigi), (TURNBACKHOAX_PATH, turnbackhoax), (GOOGLE_FACT_CHECK_PATH, google)]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(tmp_path / path)

    archive = load_archive(tmp_path)

    assert archive.columns.tolist() == ARCHIVE_COLUMNS
    # Every Komdigi and TurnBackHoax row and every AFP review, whatever its verdict label; Tirto and TBH rows
    # of the Google table are not AFP and stay out.
    assert archive["source_url"].tolist() == ["k/a", "t/d", "t/e", "t/c", "k/b", "a/g", "a/h", "t/f"]
    assert archive["year"].tolist() == [2023, 2024, 2024, 2024, 2024, 2024, 2024, 2025]
    # One AFP row per review URL: its claims sorted and joined.
    assert archive["claim_text"].tolist()[5] == "G1\nG2\nG3"
    assert archive["published_at"].tolist()[5] == pd.Timestamp("2024-03-04 03:00", tz="Asia/Jakarta")
    assert archive["text"].tolist() == [
        "[HOAKS] A\ntidak benar",
        "[PARODI] D\n",
        "E\n",
        "[SALAH] C\nVideo editan.",
        "[HOAKS] B\nhasil rekayasa AI",
        "Video buatan AI\nG1\nG2\nG3",
        "Foto lama\nG4",
        "[PENIPUAN] F\nkonten buatan AI",
    ]
    assert str(archive["published_at"].dt.tz) == "Asia/Jakarta"
    assert mentions_ai(archive["text"]).tolist() == [False, False, False, False, True, True, False, True]


def test_load_archive_rejects_afp_row_without_review_date(tmp_path):
    empty = pd.DataFrame(
        {
            "title": pd.Series([], dtype="str"),
            "claim_text": pd.Series([], dtype="str"),
            "explanation": pd.Series([], dtype="str"),
            "content": pd.Series([], dtype="str"),
            "textual_rating": pd.Series([], dtype="str"),
            "source_url": pd.Series([], dtype="str"),
            "published_at": pd.Series([], dtype="datetime64[us, Asia/Jakarta]"),
        }
    )
    google = pd.DataFrame(
        {
            "claim_text": ["G"],
            "publisher_site": [AFP_SITE],
            "source_url": ["a/g"],
            "review_title": ["T"],
            "textual_rating": ["Benar"],
            "published_at": pd.Series([None], dtype="datetime64[us, UTC]"),
        }
    )
    for path, table in [(KOMDIGI_PATH, empty), (TURNBACKHOAX_PATH, empty), (GOOGLE_FACT_CHECK_PATH, google)]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(tmp_path / path)

    with pytest.raises(ValueError, match="review date"):
        load_archive(tmp_path)
