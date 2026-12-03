# Fellowship update, 3 December 2026

Twelve slides following the fellowship PDF's flow: scope, a first look at the X data (the 12 Nov "EDA on
Brandwatch data"), then "The Growing Risk" (EDA of hoaxes before vs after generative AI: keywords, topics,
actors, forms), then the DPR wave, method and next steps. Each title states the takeaway; the caveat line is
meant to be said out loud.

Regenerate charts and deck from the repo root:

```sh
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/charts.py      # 01 timeline, 05 forms, DPR-wave counts
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/keywords.py    # 02
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/topics.py      # 03 (about 5 minutes)
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/actors.py      # 04
uv run python presentations/2026-12-03/build_deck.py                                 # deck.html
```

`charts.py` reads `data/layer1_prepare/x_only.parquet`; rerun it only when that table holds the full export
(not during or after a sample run). Slides 3–5 come from the full-export run's tables, kept in
`data/full_export/` (the 25% sample run's tables, in `data/sample_25pct/`, give the same shares).

Before vs after: Komdigi's false-rated claims, before = Jan 2019–Nov 2022 (10,393), after = Dec 2022–Nov 2026
(6,774). The split marks ChatGPT's release on 30 Nov 2022; it is not a cause. Komdigi is the PDF's named data
source and the one archive that covers both periods.

## 1. Cover

## 2. The study now covers the August 2025 DPR protest wave on X

Chart: `01_export_timeline.png`

- 47,275 X posts, 1 Aug–31 Oct 2025 (Jakarta time): 16,673 replies, 12,107 quotes, 18,495 other.
- Peak on 29 Aug 2025 with 7,723 posts; 81% of posts fall between 25 Aug and 10 Sep.

Caveat: the export is what Brandwatch's query captured, not all activity on X.

## 3. Most photos carry text, but 94% of videos are already gone

No chart; all 47,275 X posts run end to end through the pipeline (`data/full_export/layer1_prepare/`).

- 85% of 16,658 photos carry at least 5 words of OCR text (`media_ocr` in `image`); 58% carry 20 or more.
- 27% of 23,160 posts with a Brandwatch media type have no media URL (4,470) or were deleted on X (1,723).
- 309 of 4,762 video posts (6%) still have a video.
- 16,967 posts (36%) still have a photo or video to analyse.

Caveat: the 25% sample run gave the same shares (84%, 26%, 7%).

## 4. In widely shared photos, the claim is in the picture, not the post

No chart; a table of three photos from `data/full_export/layer1_prepare/image.parquet` (post text, `media_ocr`),
each shown as a thumbnail that `build_deck.py` embeds from `data/raw/media` (kept out of git). Picked from the 25
most-shared photos (by perceptual hash) with 12+ OCR words: the most-shared one, and the two that one account
spread (6th and 7th). `build_deck.py` blurs the document's leaders column (names, phone numbers) and the
screenshot's account name and picture (`PHOTOS`).

- Phash `847e5c056fc72f50`: post text "Hukum mati lah, nyawa dibayar nyawa!!"; OCR reads the Kompas headline
  "KAPOLRI Minta Maaf dan Telusuri Rantis Brimob Lindas Ojol". 2,211 quotes by 2,199 accounts, 28–29 Aug.
- Phash `faa51e948d1a8dc3`: a document headed "RAHASIA · Kepolisian Negara Republik Indonesia … perkiraan aksi
  unjuk rasa, Senin, 25 Agustus 2025". 158 replies by one account, 26–27 Aug, 2 distinct texts ("Demonstrasi
  jelas ditunggangi…").
- Phash `80bcaeb5ad12967c`: a screenshot of a post claiming a private TV station's live protest coverage was
  paid for. 160 replies by the same account, 25–27 Aug. The account posted 463 replies into 325 threads.
- No Komdigi, TurnBackHoax or Google fact-check covers the document or the screenshot, and the matcher linked
  none of these posts. Leaked "secret documents" are a recurring debunked form (Komdigi 2019, 2023;
  TurnBackHoax 2021, 2024).

Caveat: OCR misreadings are fixed on the slide (raw: "PERKIRANCA AKSI UNUK RASA"); the account is not named;
whether the document is genuine is not checked. The second most-shared photo overall reads only "detikcom".

## 5. Grok wrote 12% of replies, and the largest burst was one image quoted 2,211 times in two days

- 2,017 of 16,673 replies are by Grok.
- The image shared most (perceptual hash `847e5c056fc72f50`): 2,227 posts by 2,199 accounts, 2,216 of them on
  28–29 Aug 2025 (Jakarta time); 2,211 are quotes, with 2,190 different texts.
- The next two images are also almost all quotes (480 of 482, 412 of 413). So the largest bursts are an image
  quoted widely, not copy-paste; on their own they are not coordination evidence, and the buzzer score's
  shared-content feature probably counts them.
- Bursts are counted per image, not per near-duplicate cluster: on the full export, clusters chain through
  near-duplicate pairs, and the largest spans 7,205 posts from 1 Aug to 30 Oct.

Caveat: Grok is counted by account name; what Grok said is not yet coded.

## 6. After 2022, Komdigi's debunks moved from COVID claims to scam links and impersonation

Chart: `02_keywords.png` — top 10 words most distinctive of each period (log-odds with an informative Dirichlet prior).

- COVID: 8.6% of debunked claims before, 1.6% after.
- Link (*tautan*): 0.2% → 7.7%; impersonation (*mengatasnamakan*): 10.0% → 19.1%.
- No AI-related word in the top 10 after; the after list is scams and 2024-election names (Gibran, Purbaya, *pj*).

Caveat: "di" and "yang" in the before list probably reflect a change in Komdigi's title wording.

## 7. After 2022, political claims doubled to 29% of Komdigi's debunks; scams grew to 37%

Chart: `03_topics.png` — the board's narrative method (IndoBERT embeddings, KMeans with 8 clusters).

- Politicians and elections: 15.1% → 29.1%.
- Scams (fake registration links, impersonated official accounts, fake job vacancies): 20.3% → 37.2%.
- COVID and health: 13.7% → 6.4%.

Caveat: topic names were assigned by reading example titles; review them. Two before-period clusters are
mixed (41% of before items).

## 8. After 2022, Prabowo's share of Komdigi's debunks tripled while Jokowi's held steady

Chart: `04_actors.png` — people named in claim titles per 1,000 fact-checks (Indonesian NER model).

- Prabowo 20.0 → 59.3; Gibran 1.5 → 21.4; Purbaya 0 → 14.6; Jokowi 58.7 → 57.3.

Caveat: an AI agent's spot-check of 40 extracted names found 34 correct (85%); Prabowo and Gibran are
somewhat under-counted. The shifts follow elections and changes in office, not AI.

## 9. Video is the form fact-checkers name most

Chart: `05_archive_forms.png`

- 2023–2026, Komdigi, TurnBackHoax and AFP pooled: video 2,162, photo 569, screenshot 75, audio 11.

Caveat: 13,452 of 16,269 titles name no form, so these are lower bounds.

## 10. About 1 in 18 fact-checks during the DPR wave concerned AI-made content, including deepfakes of protest figures

- 1 Aug–31 Oct 2025: 49 of 899 false-rated fact-checks (Komdigi 38 of 431, AFP 8 of 35, TurnBackHoax 3 of 433); Tirto adds 2 of 110.
- Examples: Ahmad Sahroni "arrest" video, DPR member "meeting students" video, TNI officer rejecting allowances (Komdigi); AI-made student demonstration video and Sri Mulyani "beban negara" (AFP).

Caveat: an AI agent read every Komdigi and TurnBackHoax match; people have not yet checked them.

## 11. Similarity scores alone mislabel posts as hoaxes, so the study relies on human coding

- A condolence post for Affan Kurniawan matched a fact-check about missing Qur'an verses.
- None of 24 sampled posts above the 0.70 cutoff made the matched claim.

Caveat: these checks were run by an AI agent during pipeline development, not by human coders.

## 12. Human coding turns these signals into evidence for both research questions

| Question | Material | Human coding |
|---|---|---|
| RQ1 — how common debunked claims and documented AI were in the DPR wave | 222-post stratified sample, two reviewers, κ ≥ 0.7 | Not started; first, both reviewers code the same 36 posts |
| RQ1 — how confirmed claims spread through replies and quotes | 1,012 fact-checks → candidate posts → human screening | Not started; scope code (yes/no) per fact-check first |
| RQ1 — how fact-checked hoaxes changed with generative AI | Keywords, topics and actors before vs after (Komdigi); 275-item sample to validate the AI keyword count | Analysis done; 275-item check not started |
| RQ2 — labelling policy | AI disclosure code in the coded sample | Not started; coded along with the 222 posts |
| Pipeline — all 47,275 posts through the board's pipeline | 25% sample, then the full export, end to end | Not needed; done |

Caveat: no prevalence figure exists yet: no sheet has been coded (status on 3 Dec 2026). All coding sheets are ready
to download from the notebooks (`progress_2026-11-26.py`, `rq1b_confirmed_claims.py`, `fact_check_archive_trends.py`).
