"""Backup chart: for protest claims we could trace in the X export, days from the claim's first post to its first fact check.

Each claim has a hand-written search pattern for posts that make the claim; posts that debunk it (marked [SALAH],
hoaks, klarifikasi and similar) are excluded. The earliest matching posts were read by hand to confirm they make the
claim. The first fact check is the earliest publication among Komdigi, TurnBackHoax and AFP for that claim.
Claims with no post about them in the export are listed in NOT_FOUND and on the slide, not drawn.
Run from the repo root: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-08/fact_check_speed.py
Writes presentations/2026-12-08/09_fact_check_speed.png and prints every date it draws.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.dates import DateFormatter, DayLocator  # noqa: E402

from charts import ACCENT, AMBER, MUTED, RUN, TZ, WHITE, save  # noqa: E402
from pipeline.fact_check_archive import load_archive  # noqa: E402

# Original fact-check title -> pattern (lowercase) for X posts that make the claim.
CLAIMS = {
    "[SALAH] 25 Agustus 2025 Bakal Ada Demo Pembubaran DPR": r"25 agustus.{0,60}bubar|bubar.{0,60}25 agustus",
    "[SALAH] Video Jakarta Membara, Demo 25 Agustus 2025": r"jakarta membara",
    "[SALAH] 10 Brimob Tewas Dalam Pengamanan Demo": r"\b(?:10|sepuluh) (?:anggota |personel )?brimob",
    "[SALAH] PBB Gelar Sidang Darurat, Resmi Bubarkan DPR Indonesia": r"pbb.{0,40}(?:sidang|turun tangan).{0,60}bubar",
    "[SALAH] Pasha Ungu Mengundurkan Diri dari DPR": r"pasha.{0,40}(?:mundur|mengundurkan)",
    "[HOAKS] Massa di Bandung Bakar Rumah Milik Ahmad Sahroni": r"rumah (?:ahmad )?sahroni di bandung|bandung.{0,30}rumah (?:ahmad )?sahroni",
    "[SALAH] Bagi-bagi Uang Hasil Bongkar Brankas Milik Sahroni": r"(?s)(?=.*sahroni)(?=.*brankas)(?=.*(?:disebar|dibagi|bagi-bagi|dilempar))",
    "[SALAH] Penemuan Alat Bantu Seks di Kediaman Ahmad Sahroni": r"(?:alat bantu seks|sex ?toys?|dildo).{0,100}sahroni|sahroni.{0,100}(?:alat bantu seks|sex ?toys?|dildo)",
    "[SALAH] Ahmad Sahroni Jatuh Pingsan Rumahnya Dijarah": r"sahroni.{0,60}pingsan|pingsan.{0,60}sahroni",
    "[SALAH] Rumah Dinas Wagub Jatim Emil Dardak Dibakar dan Dijarah Massa": r"emil dardak.{0,80}(?:dibakar|dijarah)|(?:dibakar|dijarah).{0,80}emil dardak",
    "[HOAKS] Ahmad Sahroni Minta Warga Kembalikan Flashdisk Miliknya": r"flash ?dis[kc] (?:milik )?(?:ahmad )?sahroni|sahroni.{0,40}(?:minta|kembalikan).{0,40}flash ?dis[kc]",
}
# Posts that debunk a claim rather than make it.
DEBUNK = r"❌|\[salah\]|\bhoaks\b|\bhoax\b|klarifikasi|faktanya|cek fakta|\bmisleading\b"
NOT_FOUND = [
    "Tentara Jepang dan Australia Ikut Jaga Demonstrasi pada 25 Agustus 2025",
    "Video Ahmad Sahroni Ditangkap Polisi Spanyol",
    "Ahmad Sahroni Ditangkap saat Pulang dari Singapura",
    "Video Warga Surabaya ke Jakarta, Ikut Demo Bubarkan DPR",
]


def main() -> None:
    posts = pd.read_parquet(RUN / "layer1_prepare" / "x_only.parquet", columns=["created_at", "full_text"])
    text = posts["full_text"].fillna("").str.lower()
    claim_making = ~text.str.contains(DEBUNK, regex=True)
    archive = load_archive(RUN)
    rows = []
    for title, pattern in CLAIMS.items():
        matches = posts[text.str.contains(pattern, regex=True) & claim_making].sort_values("created_at")
        first_post = matches["created_at"].iloc[0].tz_convert(TZ)
        checks = archive[archive["title"].str.strip().str.lower().str.endswith(title.split("] ", 1)[1].lower())]
        first_check = checks["published_at"].min().tz_convert(TZ)
        lag = (first_check.normalize() - first_post.normalize()).days
        print(f"{title}: first post {first_post:%d %b %H:%M} ({len(matches)} claim posts); first check {first_check:%d %b} "
              f"by {checks.sort_values('published_at')['source'].iloc[0]}; {lag} days; first post: "
              f"{' '.join(matches['full_text'].iloc[0].split())[:120]}")
        rows.append((title, first_post.tz_localize(None).normalize(), first_check.tz_localize(None).normalize(), lag))
    rows.sort(key=lambda row: row[1])  # earliest first post at the top
    fig, ax = plt.subplots(figsize=(11.0, 0.46 * len(rows) + 0.7))
    for y, (title, post, check, lag) in enumerate(reversed(rows)):
        start, end = min(post, check), max(post, check)
        ax.plot([start, end], [y, y], color=MUTED, linewidth=3, solid_capstyle="round", zorder=1)
        ax.scatter([post], [y], s=90, color=ACCENT, zorder=3, label="First X post about the claim" if y == 0 else None)
        ax.scatter([check], [y], s=90, color=AMBER, zorder=3, label="First fact check" if y == 0 else None)
        note = f"{lag} days later" if lag > 0 else f"checked {-lag} day before it reached X" if lag < 0 else "same day"
        ax.text(end + pd.Timedelta(hours=14), y, note, va="center", fontsize=10.5, color=WHITE)
        ax.text(pd.Timestamp("2025-08-18"), y + 0.32, title, fontsize=10.5, color=WHITE, va="center")
    ax.set_yticks([])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(pd.Timestamp("2025-08-18"), pd.Timestamp("2025-09-12"))
    ax.xaxis.set_major_locator(DayLocator(bymonthday=[18, 22, 26, 30, 3, 7]))
    ax.xaxis.set_major_formatter(DateFormatter("%-d %b"))
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    save(fig, "09_fact_check_speed")


if __name__ == "__main__":
    main()
