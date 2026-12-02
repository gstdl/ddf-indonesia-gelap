# Fellowship update, 3 December 2026

Seven slides. Each title states the takeaway; the caveat line is meant to be said out loud.
Regenerate the charts with:

```sh
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/charts.py
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/delay.py
```

The PNGs have transparent backgrounds and white text, for the dark deck template.

## 1. The study now covers the August 2025 DPR protest wave on X

Chart: `01_export_timeline.png`

- 47,275 X posts in the Brandwatch export, 1 Aug–31 Oct 2025 (Jakarta time): 16,673 replies, 12,107 quotes, 18,495 other.
- Posting peaked on 29 Aug 2025 with 7,723 posts. 81% of all posts fall between 25 Aug and 10 Sep.
- The scope moved from the February–March #IndonesiaGelap wave to the August DPR wave because that is what the export covers.

Caveat: the export is what Brandwatch's query captured, not all activity on X.

## 2. AI-related debunks rose sharply after 2023 at all three fact-checkers

Chart: `02_archive_ai_share.png`

| Year | Komdigi | TurnBackHoax | AFP Periksa Fakta |
|---|---:|---:|---:|
| 2022 | 0.0% of 1,528 | 0.0% of 1,695 | 0.0% of 126 |
| 2023 | 0.3% of 1,619 | 0.6% of 2,385 | 4.5% of 156 |
| 2024 | 3.4% of 1,931 | 3.9% of 3,698 | 3.7% of 218 |
| 2025 | 10.5% of 1,616 | 3.6% of 1,512 | 25.0% of 180 |
| 2026 | 18.5% of 1,482 | 14.1% of 1,273 | 25.1% of 199 |

- Share of false-rated fact-checks whose text mentions AI, kecerdasan buatan or artifisial, artificial intelligence, deepfake, or the AI detector Hive Moderation.
- This answers the proposal's RQ1 question directly: how hoaxes changed with generative AI, as seen by fact-checkers.

Caveat: keyword-based and not yet validated (a 275-item human-coded sample is ready); it shows what fact-checkers covered, not how common hoaxes were. Compare each archive with itself: Komdigi is read from full articles, TurnBackHoax from a short conclusion, AFP from the claim and title only. 2026 runs to 1 December.

## 3. Video is the form fact-checkers name most

Chart: `03_archive_forms.png`

- 2023–2026, three archives pooled: video 2,162, photo 569, screenshot 75, audio 11.
- 13,452 of 16,269 titles name no form, so these are lower bounds.

Caveat: form is read from the title wording only.

## 4. About 1 in 18 fact-checks during the DPR wave concerned AI-made content, including deepfakes of protest figures

No chart; use the numbers and two or three examples.

- 1 Aug–31 Oct 2025: 49 of 899 false-rated fact-checks mention AI-made content (Komdigi 38 of 431, AFP 8 of 35, TurnBackHoax 3 of 433). Tirto adds 2 of 110.
- Reading all 41 Komdigi and TurnBackHoax matches: each describes AI-made content (cloned voices, AI video, images confirmed with Hive Moderation). This is one reader's check, not the coded validation.
- Protest-related examples:
  - "Video Perwira TNI Menolak Kenaikan Pajak dan Tunjangan" (Komdigi)
  - "Video Anggota DPR Temui Mahasiswa saat Demo Agustus 2025" (Komdigi)
  - "Video Ahmad Sahroni Ditangkap Polisi Spanyol" (Komdigi)
  - "Ferry Irwandi Tuduh TNI Dalang Kerusuhan" (Komdigi)
  - "Video demonstrasi mahasiswa ini buatan AI" (AFP)
  - "Video Sri Mulyani sebut guru 'beban negara' adalah buatan AI" (AFP; also debunked by Komdigi)
- Many others are AI voice clones of officials promoting online gambling or offering fake aid.

Caveat: fact-checks show which AI content got debunked, not how much circulated on X. TurnBackHoax's low count reflects its short conclusion text, not fewer AI cases.

## 5. Similarity scores alone mislabel posts as hoaxes, so the study relies on human coding

No chart.

- Example a person can check: a high-scoring post mourned Affan Kurniawan; the fact-check it matched addressed missing Qur'an verses.
- In exploratory AI-assisted checks during pipeline development, none of 24 sampled posts above the 0.70 similarity cutoff made the same claim as its matched fact-check, and the 0.85 cutoff missed both matches found by searching from the fact-checks.
- The pipeline therefore finds candidates for people to review; counts of matches are not prevalence.

Caveat: say that these checks were done by an AI agent during development, not by human coders. The coding design (slide 7) is what produces evidence.

## 6. AFP fact-checks arrive about two weeks after a claim circulates

Chart: `06_factcheck_delay.png`

- Median days from the claim date to AFP's fact-check, 2023–2026 pooled: 14 days (middle half 8–23), n = 736. Only 22% arrive within a week.
- By year: 22 days in 2023, 14 in 2024 and 2025, 10 in 2026.
- This is a response-time measure for RQ2 (where the policy response breaks down).

Caveat: the claim date is set by the fact-checker. 23 reviews with the claim dated after the review were excluded as data errors. If asked: AI-related fact-checks took a median of 12 days against 14 for others (n = 107 vs 629), too small a difference to claim anything.

## 7. What we will be able to say after coding, and when

| Question | Material | State |
|---|---|---|
| RQ1 — how much DPR-wave content asserted debunked claims or documented AI | 222-post stratified sample, two reviewers, κ ≥ 0.7 | Sample and coding guide ready |
| RQ1 — how confirmed claims spread through replies and quotes | 1,012 Aug–Oct 2025 fact-checks → candidate posts → human screening | Seed list ready for scope coding |
| RQ1 — how fact-checked hoaxes changed with generative AI (slides 2–3) | 275-item validation sample of the three archives | Sample ready; corrects the keyword trend |
| RQ2 — labelling policy and response speed | Disclosure of AI content in the coded sample; delay from claim to fact-check (slide 6) | Delay done for AFP; `ai_disclosure` code in the coding guide |

Caveat: no prevalence figure exists yet; all of the above needs the human coding.
