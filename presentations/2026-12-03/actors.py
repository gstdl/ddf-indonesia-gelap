"""Slide 4: which people do debunked hoax claims name, before vs after generative AI?

Run: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/actors.py
Writes presentations/2026-12-03/04_actors.png and prints every number it plots.

Data: Komdigi rows of load_archive(Path("data")); every Komdigi row is a debunk. Reads claim_text (the title
without its "[HOAKS]" label), not the article body.

Decision rules
- BEFORE = published 1 Jan 2019 - 30 Nov 2022 (Asia/Jakarta); AFTER = 1 Dec 2022 (ChatGPT was released on
  30 Nov 2022) - latest item. The 2018 rows are excluded; any row before 2019 other than those raises.
- People = PER entities of the Indonesian NER model NER_MODEL at NER_REVISION (Nergrit labels, uncased BERT),
  run on lowercased claim_text with word-level aggregation ("first"). No score threshold.
- An entity's name is its lowercased character span with ’ replaced by ' and whitespace collapsed; names
  are then merged by MERGES (verified same-person variants). A person counts once per fact-check (row).
  Spans that name two people ("prabowo sandi") are left as they are, not split.
- Rate = fact-checks naming the person per 1,000 fact-checks of the period.
- Chart: top 10 people by AFTER rate (ties broken by name), BEFORE and AFTER rate side by side.
- Validation: 40 random entity mentions (seed VALIDATION_SEED), read in context by hand; VALIDATION_LABELS
  holds the verdicts. A mention is correct only if its span is exactly one person's name (an honorific, a
  degree or a nickname is allowed); a non-person, a fragment or a span joining two people is wrong.
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import pipeline as hf_pipeline

from pipeline.fact_check_archive import load_archive
from pipeline.hf import DEVICE

OUT = Path(__file__).parent / "04_actors.png"
TZ = "Asia/Jakarta"
BEFORE_START = pd.Timestamp("2019-01-01", tz=TZ)
AFTER_START = pd.Timestamp("2022-12-01", tz=TZ)
EXCLUDED_2018_ROWS = 13
NER_MODEL = "cahya/bert-base-indonesian-NER"
NER_REVISION = "a3a3fa494cf7555ef87f446af5e826de3ed181c0"
TOP_CHART = 10
TOP_PRINT = 15
VALIDATION_SIZE = 40
VALIDATION_SEED = 0

# Display name -> lowercased name variants merged into it. Every variant was read in context in the
# archive titles; a first name or nickname alone is merged only where all its titles name that one person.
MERGES = {
    "Jokowi": ["joko widodo", "ir. h. joko widodo"],  # Joko Widodo; "iriana jokowi" is his wife, not merged
    "Prabowo Subianto": ["prabowo", "pak prabowo"],  # "edhy prabowo", "listyo sigit prabowo" are others
    "Anies Baswedan": ["anies", "anis", "anis baswedan"],  # every "anies"/"anis" title is the Jakarta governor
    "Gibran Rakabuming Raka": ["gibran", "gibran rakabuming"],  # Surakarta mayor, then vice president
    "Purbaya Yudhi Sadewa": ["purbaya"],  # finance minister from 2025; "purbaya" appears only after 2022
    "Sri Mulyani": ["sri mulyani indrawati"],
    "Megawati Soekarnoputri": ["megawati", "megawati soekarno putri", "mega"],  # "mega": "Jokowi & Mega", PDIP
    "Mahfud MD": ["mahfud"],  # "mahfud" alone: the 2024 "Ganjar-Mahfud" ticket
    "Ahok": ["basuki tjahaja purnama", "basuki tjahja purnama"],  # Ahok is Basuki Tjahaja Purnama
    "Luhut Binsar Pandjaitan": ["luhut"],
    "Ganjar Pranowo": ["ganjar"],
    "Donald Trump": ["trump"],  # "mary anne trump" is someone else, not merged
    "Sandiaga Uno": ["sandi", "sandiaga", "sandiaga salahuddin uno"],  # "sandi": the 2019 "Prabowo-Sandi" ticket
    "Puan Maharani": ["puan"],
    "Rizieq Shihab": [
        "habib rizieq", "habib rizieq shihab", "habib rizieq syihab", "habieb rizieq", "rizieq", "rizieq syihab",
    ],  # "habib" is an honorific
    "Ma'ruf Amin": [
        "ma'ruf", "kh ma'ruf amin", "kh. ma'ruf amin", "kh.ma'ruf amin", "k.h ma'ruf amin", "k.h. ma'ruf amin",
        "maruf", "maruf amin", "kh maruf amin", "prof. dr. kh. maruf amin",  # spelled without the apostrophe
        "ruf amin", "'ruf amin",  # spans cut at the apostrophe of "Ma'ruf" / "Ma\"ruf"
    ],
    "SBY": ["susilo bambang yudhoyono"],  # SBY is Susilo Bambang Yudhoyono's common initialism
    "Vladimir Putin": ["putin", "vladmir putin"],
    "Abdul Somad": ["ustaz abdul somad", "ustadz abdul somad", "ustad abdul somad", "ust abdul somad"],
    "Erick Thohir": ["erick tohir"],
    "Bahlil Lahadalia": ["bahlil"],
    "Kaesang Pangarep": ["kaesang"],
    "Raffi Ahmad": ["raffi"],
    "Yaqut Cholil Qoumas": ["yaqut", "gus yaqut", "yaqut cholil"],  # religious affairs minister 2020-2024
    "Nadiem Makarim": ["nadiem"],
    "Rocky Gerung": ["rocky"],  # every "rocky" span sits in "Rocky Gerung"
    "Ahmad Sahroni": ["sahroni"],
    "Listyo Sigit Prabowo": ["listyo", "listyo sigit", "jenderal listyo sigit prabowo"],  # national police chief
    "Ida Dayak": ["ibu ida dayak"],  # "ibu" is an honorific
}
# (claim_text, extracted name) -> is the span exactly one person's name? Hand-read verdicts for the
# validation sample; a KeyError means the sample changed and must be read again.
VALIDATION_LABELS: dict[tuple[str, str], bool] = {
    ("Jika Terpilih Lagi, Jokowi: Pemegang Kartu Pra Kerja Dapat Gaji Meski Belum Punya Kerja", "jokowi"): True,
    ("Pesawat Bisa Terbang karena Dibawa Jin", "jin"): False,  # a genie
    ("Shin Tae-yong Mengundurkan Diri Usai Timnas Kalah dari China", "shin tae-yong"): True,
    ("Megawati Menyuap Ketua KPU Arief Budiman 2 Triliun", "megawati"): True,
    ("Jokowi dan Luhut Terima Uang Rp4,5 Triliun dari Nadiem Makarim", "luhut"): True,
    ("Kabar Adanya Pasien Positif Corona di RS Columbia Asia Medan Bersumber dari Prof. Delfitri Munir, DR., "
     "Dr.sp.THT-kl.", "dr., dr.sp.tht-kl"): False,  # academic titles only
    ("Presiden Jokowi Bagikan Bantuan Rp790 Juta Dalam Rangka Hari Kemerdekaan di Facebook", "jokowi"): True,
    ("Rocky Gerung Mendadak Ustad", "ustad"): False,  # "cleric", not a name
    ("Akun Facebook dan Nomor WhatsApp Mengatasnamakan Ketua DPRD Purbalingga Bambang Irawan",
     "bambang irawan"): True,
    ("Gibran Rakabuming dan AHY Sepakati Pembubaran DPR", "ahy"): True,  # Agus Harimurti Yudhoyono
    ("Kartini Perempuan Pemuas Sex Belanda Sekarang Jadi Pahlawan ", "kartini"): True,
    ("Indonesia akan Dibuat Menjadi Negara Komunis oleh Megawati Soekarnoputri", "megawati soekarnoputri"): True,
    ("Ridwan Kamil: Di Jawa Barat Kita Akan Mendata Siapa Saja Yang Tidak Mendukung Jokowi!!", "jokowi"): True,
    ("Akun WhatsApp mengatasnamakan Kepala Diskominfo Kabupaten Pangandaran, Tonton Guntari, S.H",
     "tonton guntari, s.h"): True,  # name with a degree
    ("Narasi dalam Poster AHY Ketua Umum Partai Demokrat Periode 2020-2025", "ahy"): True,
    ("Akun WhatsApp Mengatasnamakan Anggota DPD RI Fahira Idris", "fahira idris"): True,
    ("Wiranto: Pendukung Prabowo yang Tidak Mengakui Kemenangan Jokowi, Tangkap, Tembak Mati!", "jokowi"): True,
    ("Nelayan Kodingareng Dimanfaatkan Walhi untuk Tolak Tambang Pasir di Sulsel", "walhi"): False,  # an NGO
    ("Video Presiden Jokowi Joget Oke Gas dan Terpampang Bendera China serta Klaim Pemilu 2024 Diintervensi "
     "China", "jokowi"): True,
    ("Jokowi Minta Perbanyak Acara Wisata agar Banyak Rakyat Tewas karena Corona", "jokowi"): True,
    ("Akun WhatsApp Mengatasnamakan Ajudan Bupati Bengkalis, Ibu Amril Mukmin SE, MM",
     "amril mukmin se,"): True,  # name with a degree
    ("Akun WhatsApp dan Facebook Mengatasnamakan Kapolresta Gorontalo Kota, Ade Permana", "ade permana"): True,
    ("Video Istana Negara Rata Dengan Tanah Ternyata Sri Mulyani Temukan Dokumen Ini", "sri mulyani"): True,
    ("Video Pemindahan Jenazah Imam Samudera karena Proyek Pelebaran Jalan", "imam samudera"): True,
    ("Nanik S Deyang Tuding Dadan Hindayana Musuh dalam Selimut", "nanik s deyang"): True,
    ("Innalillahi Wainaillaihi Rohjiun Semoga Bpk H. Mat Solar Diampuni Dosanya Selama di Dunia",
     "bpk"): False,  # "Bapak" alone; the name Mat Solar is missed
    ("Cinta Laura Dukung Prabowo #2019GantiPresiden", "cinta laura"): True,
    ("Natalius Pigai Setujui Yaqut Cholil Qoumas Jadi Tahanan Rumah", "cholil qoumas"): False,  # fragment
    ("Donald Trump Sindir Isi Pidato Jokowi di PBB", "donald trump"): True,
    ("Pesan WhatsApp Mengatasnamakan Wali Kota Padangsidimpuan H. Irsan Efendi Nasution",
     "h. irsan efendi nasution"): True,
    ("Yusril Minta Ammar Zoni Dilepaskan Karena Tak Terbukti Salah", "yusril"): True,
    ("UYM: Prabowo Masih Kurang Cocok Jadi Menhan, Harusnya Coba Menjabat dari Ketua RT Dulu",
     "uym"): True,  # Ustaz Yusuf Mansur's initialism
    ("Akun Facebook Mengatasnamakan Bupati Bengkulu Selatan, Gusnan Mulyadi", "gusnan mulyadi"): True,
    ("Mantan Gubernur Jawa Timur Soekarwo Meninggal Dunia ", "soekarwo"): True,
    ("Judul Artikel Merdeka.com \"Mahfud MD: Jokowi Bapak Pahlawan Bangsa Melebihi Jenderal Sudirman\"",
     "jenderal sudirman"): True,
    ("Video Presiden Joko Widodo Hadiri Deklarasi Alumni Pangudi Luhur terkait Dukungan Lanjut Satu Periode",
     "joko widodo"): True,
    ("Kabar Meninggalnya Mbah Hosen Suporter Madura United FC", "mbah hosen"): True,
    ("Jokowi Mau Temui Rizieq di Mekkah", "rizieq"): True,
    ("Maruf Amin: Jika Ada Masyarakat Tak Mengakui Jokowi sebagai Pemimpin Selama 5 Tahun ke Depan Maka Akan "
     "Masuk Neraka 7 Turunan", "maruf amin"): True,
    ("Akun WhatsApp Mengatasnamakan Wakil Bupati Malang Didik Gatot Subroto", "didik gatot subroto"): True,
}

BEFORE_COLOR = "#9CA3AF"
AFTER_COLOR = "#4FC3F7"
MUTED = "#6B7280"
WHITE = "#FFFFFF"


def load() -> pd.DataFrame:
    archive = load_archive(Path("data"))
    komdigi = archive[archive["source"] == "Komdigi"].reset_index(drop=True)
    early = komdigi["published_at"] < BEFORE_START
    if early.sum() != EXCLUDED_2018_ROWS or set(komdigi.loc[early, "year"]) != {2018}:
        raise ValueError(f"expected {EXCLUDED_2018_ROWS} rows from 2018 before 2019, got {early.sum()}")
    komdigi = komdigi[~early].reset_index(drop=True)
    komdigi["after"] = komdigi["published_at"] >= AFTER_START
    return komdigi


def people(claims: pd.Series) -> pd.DataFrame:
    """One row per (fact-check row, person): columns row, name (merged display name or title-cased name)."""
    lower = claims.str.lower()
    if not (lower.str.len() == claims.str.len()).all():
        raise ValueError("lowercasing changed a claim's length, so entity offsets would not line up")
    ner = hf_pipeline("token-classification", model=NER_MODEL, revision=NER_REVISION,
                      aggregation_strategy="first", device=DEVICE)
    outputs = ner(lower.tolist(), batch_size=64)
    variants = [variant for listed in MERGES.values() for variant in listed]
    displays = [display.lower() for display in MERGES]
    if len(set(variants + displays)) != len(variants) + len(displays):
        raise ValueError("a merge variant is listed twice or is also a display name")
    merged = {variant: display for display, listed in MERGES.items() for variant in listed}
    merged |= {display.lower(): display for display in MERGES}
    rows = []
    for row, (text, entities) in enumerate(zip(lower, outputs)):
        for entity in entities:
            if entity["entity_group"] != "PER":
                continue
            span = " ".join(text[entity["start"]:entity["end"]].replace("’", "'").split())
            rows.append({"row": row, "span": span, "name": merged.get(span, span.title())})
    return pd.DataFrame(rows)


def validate(komdigi: pd.DataFrame, mentions: pd.DataFrame) -> tuple[int, int]:
    sample = mentions.drop_duplicates(["row", "span"]).sample(VALIDATION_SIZE, random_state=VALIDATION_SEED)
    print(f"\nValidation: {VALIDATION_SIZE} random entity mentions in context (seed {VALIDATION_SEED})")
    correct = 0
    for row, span in zip(sample["row"], sample["span"]):
        claim = komdigi.at[row, "claim_text"]
        verdict = VALIDATION_LABELS[(claim, span)]
        correct += verdict
        print(f"  [{'ok ' if verdict else 'BAD'}] {span!r:32} in {claim!r}")
    print(f"precision: {correct}/{VALIDATION_SIZE} = {correct / VALIDATION_SIZE:.0%}")
    return correct, VALIDATION_SIZE


def main() -> None:
    started = time.perf_counter()
    komdigi = load()
    n = komdigi["after"].value_counts()
    n_before, n_after = int(n[False]), int(n[True])
    last = komdigi["published_at"].max()
    print(f"Komdigi fact-checks: before (Jan 2019-Nov 2022) n={n_before}, after (Dec 2022-{last:%b %Y}) n={n_after}")
    print(f"excluded 2018 rows: {EXCLUDED_2018_ROWS}; latest item {last}")

    mentions = people(komdigi["claim_text"])
    print(f"PER entity mentions: {len(mentions)}; distinct spans {mentions['span'].nunique()}")
    print("\nMerges (variant -> display name: fact-checks merged):")
    for display, variants in MERGES.items():
        for variant in variants:
            hits = mentions.loc[mentions["span"] == variant, "row"].nunique()
            print(f"  {variant!r} -> {display}: {hits}")

    per_check = mentions.drop_duplicates(["row", "name"]).copy()
    per_check["after"] = komdigi["after"].to_numpy()[per_check["row"]]
    counts = per_check.groupby(["name", "after"]).size().unstack(fill_value=0).reindex(columns=[False, True],
                                                                                         fill_value=0)
    table = pd.DataFrame({
        "before_n": counts[False], "after_n": counts[True],
        "before_rate": counts[False] / n_before * 1000, "after_rate": counts[True] / n_after * 1000,
    })
    pd.set_option("display.width", 200)
    # The groupby index is sorted by name, so the stable sorts break count ties by name.
    for period in ("before", "after"):
        top = table.sort_values(f"{period}_n", ascending=False, kind="stable")
        print(f"\nTop {TOP_PRINT} {period.upper()} (fact-checks naming the person; rate per 1,000):")
        print(top.head(TOP_PRINT).to_string(float_format=lambda v: f"{v:.2f}"))

    correct, size = validate(komdigi, mentions)

    chart = table.sort_values("after_n", ascending=False, kind="stable").head(TOP_CHART)
    print(f"\nCharted (top {TOP_CHART} by AFTER rate per 1,000):")
    print(chart.to_string(float_format=lambda v: f"{v:.2f}"))

    plt.rcParams.update({"font.size": 13, "text.color": WHITE, "axes.labelcolor": WHITE,
                         "xtick.color": WHITE, "ytick.color": WHITE})
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    y = range(len(chart))
    height = 0.4
    # After invert_yaxis, BEFORE (i - h/2) sits above AFTER (i + h/2) for each person.
    before_y = [i - height / 2 for i in y]
    after_y = [i + height / 2 for i in y]
    ax.barh(before_y, chart["before_rate"], height=height, color=BEFORE_COLOR, label="before (Jan 2019–Nov 2022)")
    ax.barh(after_y, chart["after_rate"], height=height, color=AFTER_COLOR,
            label=f"after ChatGPT (Dec 2022–{last:%b %Y})")
    for yy, rate in zip(after_y, chart["after_rate"]):
        ax.text(rate + 0.5, yy, f"{rate:.1f}", va="center", ha="left", fontsize=9, color=WHITE)
    for yy, rate in zip(before_y, chart["before_rate"]):
        ax.text(rate + 0.5, yy, f"{rate:.1f}", va="center", ha="left", fontsize=9, color=BEFORE_COLOR)
    ax.set_yticks(list(y), chart.index, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(chart["after_rate"].max(), chart["before_rate"].max()) * 1.12)
    ax.set_xlabel("fact-checks naming the person, per 1,000")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(axis="both", color=MUTED)
    fig.text(0.01, 0.01,
             f"Komdigi hoax archive, false-rated claims; before = Jan 2019–Nov 2022 (n={n_before:,}), after = "
             f"Dec 2022–{last:%b %Y} (n={n_after:,}).\nShows Komdigi's coverage, not hoax prevalence. "
             f"People = Indonesian NER (PER) on claim titles, once per fact-check;\n"
             f"name variants merged; spot-check precision {correct}/{size} entities.",
             fontsize=9, color=BEFORE_COLOR, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT, dpi=200, transparent=True)
    print(f"wrote {OUT}")
    print(f"run time: {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
