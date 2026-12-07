# DDF presentation, 8 December 2026: storyline

Seventeen slides, built as `20261208_DDF.html` in the fellowship (Monash University Indonesia) theme of the
3 December deck, with section tabs (Background, Questions, Data, Findings, Policy, Closing). Each title states the
takeaway; the caveat line is meant to be said out loud.

Build from the repo root:

```sh
PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-08/charts.py   # charts 01–07
uv run python presentations/2026-12-08/build_deck.py                  # 20261208_DDF.html
```

`charts.py` reads `data/full_export` and `data/raw/google_fact_check_tool_id.parquet` (the 22 Aug 2026 snapshot,
copied from the google-fact-check-tool-api project). `build_deck.py` needs `data/raw/media` (kept out of git) for
the example photos; it blurs account handles.

## The argument in one paragraph (titles read in order)

Reported fact checks kept coming after ChatGPT, and political claims doubled to 29% of Komdigi's. Indonesia answers
hoaxes with criminal law and fact checks; for AI content it has a voluntary circular and a label still in study. No
study tests whether AI-made hoaxes spread differently in Indonesia, so we ask two questions. We narrowed Brandwatch to
56 terms, kept the 47,275 posts from X, and turned each photo and text post into one searchable text. Fact-checkers
reported 168 protest hoaxes during the wave, only 9 involving AI. A post counts as AI-made when two of three
detectors agree, which they rarely do; AI-labelled posts retell the protest story. Replies converge on verified
accounts, buzzer-flagged accounts reply into their threads, and monetising accounts ride the hashtags. Labels would
miss four of these patterns, which points to three policy moves.

## Slides

Slides 1–13 are the 10-minute talk; 14–27 are backup slides, hidden in the show. Each slide shows its own number only.

| # | Section | Action title | Evidence (source) | Visual |
|---|---|---|---|---|
| 1 | | Understanding the Indonesia Misinformation Landscape in the Generative AI Era | | Cover |
| 2 | Background | Reported fact checks kept coming after ChatGPT, peaking at 6,136 across Komdigi, TurnBackHoax and Google Fact Check Tools in 2024 | Komdigi, TurnBackHoax full archives (no query); Google Fact Check snapshot (112 keyword queries) | `01_fact_checks_yearly.png` |
| 3 | Questions | No study yet tests whether AI-made hoaxes spread differently in Indonesia, so we ask two questions | Guo et al. (2025); Drolsbach et al. (2025); Chrysidis et al. (2026); Vosoughi et al. (2018); Muhtadi & Wihardja (2024); Boediman (2025); Subekti et al. (2025) | Three literature reads with icons; RQ1 (spread differently?), RQ2 (policy gaps) |
| 4 | Data | Of 94,736 exported posts, we keep the 47,275 from X, which peak at 7,723 posts on 29 Aug, the day Affan Kurniawan died | `x_only.parquet`; Canva timeline photos | Small donut with platform list, large `04_export_timeline.png`, vertical event timeline |
| 5 | Findings · RQ1 | Fact-checkers reported 168 protest hoaxes during the wave, peaking at 48 the week after Affan's death; only 9 involved AI-made content | Komdigi, TurnBackHoax, AFP fact checks 1 Aug–31 Oct 2025 with a protest term in the title | `05_protest_fact_checks.png` (weekly fact checks stacked by archive, X posts per week line), 911 → 168 → 9 funnel, five claims under their original Indonesian titles with fact-check thumbnails (`fact_check_thumbs.py`) |
| 6 | Findings · RQ1 | A post counts as AI-made only when two of three detectors agree, giving 2,072 X posts (4.4%), hoax or not | `merge.parquet` detector probabilities and reply signals (`charts.py` `detector_venn`) | Flow: population (47,275 → 46,966 → 30,407 scored) → `06_detector_venn.png` text and photo Venns, two-or-more regions shaded → 2,081, replies −11 +2 (148 reply verdicts, 12 from Grok) → 2,072, steps joined by blue-chevron dividers |
| 7 | Findings · RQ1 | In our hand-coded sample, 10 of 17 AI-made posts had zero reach, yet the two most-reached posts were AI-made | 22 of 74 hand-coded posts in `data/kanzi/rebuilt_hoax_dataset_exact.xlsx`; Brandwatch reach | `08_reach_units.png` (`reach_units.py`): one square per post with its reach, four sample posts per row with image and excerpt |
| 8 | Findings · RQ1 | 277 verified accounts, the only kind X pays, receive 44% of all replies and quotes | Reply and quote network (`charts.py`); labels from our rules on the export | `06_accounts_network.png`, label key, three reads |
| 9 | Policy · RQ2 | Labels would miss four patterns we found: conventional hoaxes, undetectable AI, vanished media and monetised reach | Main slides 5–8; `policy_numbers.py`; International AI Safety Report 2026 | Four gap rows with icons (found → policy → gap), report banner |
| 10 | Policy · RQ2 | AI-labelling rules in force and Indonesia's proposal | EU AI Act; China's labelling measures; South Korea's AI Basic Act; California AI Transparency Act as amended; Komdigi press release 217/HM-KKD/10/2026 | Five staggered cards ordered by effective date, with numbered sources in the footer |
| 11 | Policy · RQ2 | Three moves close the gaps: provenance duties for platforms, evidence access for fact-checkers, and demonetising repeat spreaders | Google (2025, 2026) and OpenAI (2026) announcements; X export via Brandwatch and media retrieval checks | Three cards: Google and OpenAI checker screenshots and public-access dates; media availability (100% bars); verified accounts' share of posts (13%) vs estimated reach (78%) |
| 12 | Closing | AI-made hoaxes were rare and spread unevenly; whether they travel further needs data we do not have yet | Slides 5–11 | Three columns: what we can say, what we cannot say yet, and what would settle it |
| 13 | Closing | Thank you | | Cover style |
| 14 | Backup | Backup slides | | Divider listing the backup slides |
| 15 | Backup · Background | After ChatGPT, political claims doubled to 29% of Komdigi's reported fact checks and scams grew to 37% | Komdigi full archive (no query), 3 Dec deck topics run | `03_topics_by_insight.png` |
| 16 | Backup · Background | Indonesia answers hoaxes with criminal law and fact checks; for AI content it has a voluntary circular and a label still in study | Komdigi press release 217/HM-KKD/10/2026; UU ITE; Circular 9/2023 | Timeline, Komdigi photo and quote |
| 17 | Backup · Data | #IndonesiaGelap drew 214,286 posts a day, so we narrowed Brandwatch to 56 terms across five DPR-wave storylines | Movement table; `data/raw/brandwatch-query.md` | `02_movement_volume.png`, divider, queries |
| 18 | Backup · Data | Pre-processing turns each post into one searchable text, so claims inside the 85% of photos that carry text reach the hoax matcher | Walkthrough steps 0.2–0.6 (videos left out) | Five steps, each with an example |
| 19 | Backup · Findings · RQ1 | Where we could trace a claim to its first X post, fact-checkers published 2 to 5 days later; one claim was checked before it reached X | `fact_check_speed.py`: hand-written search per claim, debunks excluded, first posts read by hand | `09_fact_check_speed.png`, eleven claims; claims with no post in the export listed in the speaker notes |
| 20 | Backup · Findings · RQ1 | Two of three detectors must agree for a post to count as AI-made, giving 2,072 posts (4.4%) although single detectors flag 0.1% to 56% | `merge.parquet` signals | Former slide 6: fan-out detection flow; strip explaining 2,072 vs 8 reply verdicts |
| 21 | Backup · Findings · RQ1 | Single detectors disagree widely on the same posts, so the AI-made label rests on which two agree | Hugging Face checkpoints; `merge.parquet` | Table of seven models with flag rates |
| 22 | Backup · Findings · RQ1 | The 10,917 photo posts were already part of the 30,407 scored posts | `data/review/slide06_photo_caption_text_scores.parquet`; Brandwatch X export | Paired caption/photo flags and two illustrated posts with opposite detector results |
| 23 | Backup · Findings · RQ1 | The reach comparison rests on 22 hand-coded posts, too few to say AI-made posts spread further | `data/kanzi/rebuilt_hoax_dataset_exact.xlsx` via `groups()`; Brandwatch reach definition | Funnel 612 → 74 → 22 with exclusions; table of the 22 posts (reach, followers, engagement, claim, copies); notes on reach, AI-made rule, hoax status, accounts, copying |
| 24 | Backup · Findings · RQ1 | Half of AI-labelled posts name the DPR, and all 15 of their most common words also appear in protest fact checks | AI-labelled photo and text posts; protest fact-check titles | `07_ai_top_words.png`, two example images |
| 25 | Backup · Findings · RQ1 | Each of the 9 buzzer-flagged bridges replies to or quotes 5 to 8 of the most-replied accounts, which reply to none of them | `accounts_top_receivers_and_bridges.txt`; reply and quote network (`accounts_top_chart.py`) | `accounts_top_network.png`: 22 named accounts and 139 connectors |
| 26 | Backup · Findings · RQ1 | Only 98 of the 304 traceable replies to replies are two people talking; the rest are self-threads and Grok chats | `reply_chains.py` on reply links in `x_only.parquet` | Funnel 16,673 → 1,295 → 304; three thread cards (self-thread, Grok chat, two people) with masked example excerpts and English glosses |
| 27 | Backup | References for the literature slide | Publisher pages and Crossref, checked 6 Dec 2026 | Reference list with DOIs |

## Caveats to say out loud

- Fact-checks show what was debunked, not what circulated. The ChatGPT date marks a split, not a cause.
- The pipeline's similarity hoax label pairs posts with unrelated claims (the 12 most common strict matches are all
  wrong), so the deck reports hoaxes from the fact-check side and counts no hoax posts on X.
- AI, buzzer and monetising labels are automated candidates. Without a labelled sample there is no prevalence
  figure; the next step benchmarks the detectors on known-origin content (fact-checked AI cases) instead of hand-coding.
- The monetising patterns catch some false positives (e.g. a post insulting someone's "bokep" collection).
- 93% of video posts came without a media link in the Brandwatch export; that may be how Brandwatch exports video,
  not deletion. Only the 1,699 photos (9%) and 24 videos whose links answer 403/404/410 are known removals.
- The pipeline's interaction network (step 4.1) drops replies and quotes through a URL pattern bug; slide 12 rebuilds
  the network from the reply and quote links in `charts.py`.
- #KawalPutusanMK's figures in the movement table do not reconcile (1.29 million over 14 days is 92,000 a day).
- UU ITE, Circular 9/2023, EU AI Act and China labelling citations must be checked before presenting.
