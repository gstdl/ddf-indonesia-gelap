# Fellowship update, 3 December 2026

Nine slides following the fellowship PDF's flow: scope, then "The Growing Risk" (EDA of hoaxes before vs
after generative AI: keywords, topics, actors, forms), then the DPR wave, method and next steps. Each title
states the takeaway; the caveat line is meant to be said out loud.

Regenerate charts and deck from the repo root:

```sh
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/charts.py      # 01 timeline, 05 forms, DPR-wave counts
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/keywords.py    # 02
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/topics.py      # 03 (about 5 minutes)
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-03/actors.py      # 04
uv run python presentations/2026-12-03/build_deck.py                                 # deck.html
```

Before vs after: Komdigi's false-rated claims, before = Jan 2019–Nov 2022 (10,393), after = Dec 2022–Nov 2026
(6,774). The split marks ChatGPT's release on 30 Nov 2022; it is not a cause. Komdigi is the PDF's named data
source and the one archive that covers both periods.

## 1. Cover

## 2. The study now covers the August 2025 DPR protest wave on X

Chart: `01_export_timeline.png`

- 47,275 X posts, 1 Aug–31 Oct 2025 (Jakarta time): 16,673 replies, 12,107 quotes, 18,495 other.
- Peak on 29 Aug 2025 with 7,723 posts; 81% of posts fall between 25 Aug and 10 Sep.

Caveat: the export is what Brandwatch's query captured, not all activity on X.

## 3. After 2022, Komdigi's debunks moved from COVID claims to scam links and impersonation

Chart: `02_keywords.png` — top 10 words most distinctive of each period (log-odds with an informative Dirichlet prior).

- COVID: 8.6% of debunked claims before, 1.6% after.
- Link (*tautan*): 0.2% → 7.7%; impersonation (*mengatasnamakan*): 10.0% → 19.1%.
- No AI-related word in the top 10 after; the after list is scams and 2024-election names (Gibran, Purbaya, *pj*).

Caveat: "di" and "yang" in the before list probably reflect a change in Komdigi's title wording.

## 4. After 2022, political claims doubled to 29% of Komdigi's debunks; scams grew to 37%

Chart: `03_topics.png` — the board's narrative method (IndoBERT embeddings, KMeans with 8 clusters).

- Politicians and elections: 15.1% → 29.1%.
- Scams (fake registration links, impersonated official accounts, fake job vacancies): 20.3% → 37.2%.
- COVID and health: 13.7% → 6.4%.

Caveat: topic names were assigned by reading example titles; review them. Two before-period clusters are
mixed (41% of before items).

## 5. After 2022, Prabowo's share of Komdigi's debunks tripled while Jokowi's held steady

Chart: `04_actors.png` — people named in claim titles per 1,000 fact-checks (Indonesian NER model).

- Prabowo 20.0 → 59.3; Gibran 1.5 → 21.4; Purbaya 0 → 14.6; Jokowi 58.7 → 57.3.

Caveat: an AI agent's spot-check of 40 extracted names found 34 correct (85%); Prabowo and Gibran are
somewhat under-counted. The shifts follow elections and changes in office, not AI.

## 6. Video is the form fact-checkers name most

Chart: `05_archive_forms.png`

- 2023–2026, Komdigi, TurnBackHoax and AFP pooled: video 2,162, photo 569, screenshot 75, audio 11.

Caveat: 13,452 of 16,269 titles name no form, so these are lower bounds.

## 7. About 1 in 18 fact-checks during the DPR wave concerned AI-made content, including deepfakes of protest figures

- 1 Aug–31 Oct 2025: 49 of 899 false-rated fact-checks (Komdigi 38 of 431, AFP 8 of 35, TurnBackHoax 3 of 433); Tirto adds 2 of 110.
- Examples: Ahmad Sahroni "arrest" video, DPR member "meeting students" video, TNI officer rejecting allowances (Komdigi); AI-made student demonstration video and Sri Mulyani "beban negara" (AFP).

Caveat: an AI agent read every Komdigi and TurnBackHoax match; people have not yet checked them.

## 8. Similarity scores alone mislabel posts as hoaxes, so the study relies on human coding

- A condolence post for Affan Kurniawan matched a fact-check about missing Qur'an verses.
- None of 24 sampled posts above the 0.70 cutoff made the matched claim.

Caveat: these checks were run by an AI agent during pipeline development, not by human coders.

## 9. Human coding turns these signals into evidence for both research questions

| Question | Material | State |
|---|---|---|
| RQ1 — how common debunked claims and documented AI were in the DPR wave | 222-post stratified sample, two reviewers, κ ≥ 0.7 | Guide and sample ready |
| RQ1 — how confirmed claims spread through replies and quotes | 1,012 fact-checks → candidate posts → human screening | Ready for scope coding |
| RQ1 — how fact-checked hoaxes changed with generative AI | Keywords, topics and actors before vs after (Komdigi); 275-item sample to validate the AI keyword count | Done; sample ready |
| RQ2 — labelling policy | AI disclosure code in the coded sample | Code added |

Caveat: no prevalence figure exists yet.
