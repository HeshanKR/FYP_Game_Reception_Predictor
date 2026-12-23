# Issues Across All Notebooks

**FYP: Adaptive Explainable Ensemble for Pre-Launch Steam Game Reception Prediction**
**Source:** all notebook `.md` files received (NB01–NB17, Steam EDA, Play Store track).
**Companion file:** `claude/notebook_map.md` holds the key values and the full cross-notebook conflicts table.

**Status key:**
- **Re-run:** the code needs fixing, then the notebook must be run again.
- **Fix text:** the code is right, but a text cell, summary or label is wrong.
- **Decide:** a choice the user has to make before the work can continue.
- **Verify:** a claim not yet checked against output.

---

## 1. Critical: changes numbers or conclusions

| # | Notebook | Issue | Status | Fix |
|---|---|---|---|---|
| 1.1 | NB15, NB16 | Hyperparameters are stale. The 75% run gives 0.6690, which only the old settings (depth 8, lr 0.05, l2 3) produce. The tuned values from `03_winner_hyperparameters.json` are depth 4, lr 0.1, l2 5, and give 0.6603. Both notebooks import `CATBOOST_PARAMS` from `src/config.py`. | Re-run | Check `src/config.py` `CATBOOST_PARAMS` against the JSON. Re-run NB15 and NB16. Then update their numbers and the "0.6690" references. |
| 1.2 | NB12 | Summary (Sec 6) quotes Model D 0.6690 (CI [0.6531, 0.6840]), router 0.6761 (CI [0.6604, 0.6924]), and a "+0.0106 gain". None of these appear in any output. Output gives 0.6603 [0.6455, 0.6747] and 0.6735 [0.6588, 0.6894]. | Fix text | Replace the summary with the output values. Remove the "reproducibility gap" claim, since the code reproduces NB04 exactly. |
| 1.3 | NB12 | Reload check expects 0.6690 and prints a WARNING. The expected value is stale. | Fix text | Set the expected value to 0.6603 (from `tier_ablation.csv`). |
| 1.4 | NB12 | Text says 953 games routed to Model E. Output shows 1,252 (30.7%). | Fix text | Replace 953 with 1,252. |
| 1.5 | NB17 | Text says 953 consulted games (Sec 4 comment, Sec 7). Output shows 1,252. | Fix text | Replace 953 with 1,252. Re-run the note or remove the "re-run required" note, since the outputs are present. |
| 1.6 | NB17 | Summary (Sec 7) quotes the router as 0.6761 with a gain of 0.0071 over a Model D of 0.6690. Output gives 0.6735 and 0.6603 (gain 0.0132). The "residual 0.0035 gap" claim is also stale. | Fix text | Use the output values. |
| 1.7 | NB17 | Claims the net +66 corrections are "the mechanism behind" the router's Macro F1 gain. That counts individual predictions, not Macro F1. | Verify | Recompute Macro F1 on the switched games, or soften the claim. |
| 1.8 | NB13 | Sec 5 and Sec 7 compare the MLP with Model D = 0.6690 and router = 0.6796. Correct values are 0.6603 and 0.6735. | Fix text | Update the comparison values and the suggested wording. |
| 1.9 | NB14 | Projection uses 23.4% routing. NB04 gives 1,252 (30.7%). Savings are 71.5% in the text; with 30.7% they are about 64%. | Re-run | Set the rate to 0.307 in Sec 6, re-run, and update the Sec 7 wording. |
| 1.10 | NB11 | Experiment 3 (label smoothing) drops `scale_pos_weight`, so it is not comparable to the baseline. The correct control is ε = 0 at 0.6408. | Re-run | Add `scale_pos_weight` to the smoothing model, or compare against 0.6408 and say so. |
| 1.11 | NB11 | Experiment 5 (gated fusion) is compared with 0.6622. NB12 measured Model E alone on the full test set at 0.6485. | Verify | Find where 0.6622 comes from. Use 0.6485 if it is the full-test value. |
| 1.12 | NB11 | Sec 8 text says gated fusion "fixes Model E's core failure". Result is −0.0167 vs Model D. | Fix text | Replace with the actual result. |
| 1.13 | NB11 | Epsilon (label smoothing) and pos_weight (WCE) were chosen on the test set. | Fix text | Say so explicitly, or choose on CV. |
| 1.14 | NB04 | Sec 9 (≈line 1211) overwrites `routing_ablation.csv` after Sec 8b (≈line 1099) adds the T4+E row. The router row is lost on each run. | Re-run | Save Sec 8b and Sec 9 to separate files, or remove the overwrite. |
| 1.15 | NB04 | Sec 4 text gives depth 8, lr 0.05, iter 200, l2 3. Code uses the tuned values. | Fix text | Update the text to depth 4, lr 0.1, iter 1000, l2 5. |
| 1.16 | Play Store (prep and all16) | Two clean datasets share the filename `playstore_clean_dataset.csv`: 102,215 rows (14 categories) and 109,363 rows (16 categories, including Educational and Music). Results cannot be reproduced from the filename. | Decide | Decide whether Educational and Music are games (see 4.1). Regenerate and give each file a distinct name. |

---

## 2. Important: wrong or unverified text, unclear results

| # | Notebook | Issue | Status | Fix |
|---|---|---|---|---|
| 2.1 | NB10 | Original-threshold run gives Model D 0.6572 on the same 53 features, not 0.6603. The 0.0031 gap is not explained. | Verify | Check the split and the parameters used in NB10 against NB04. |
| 2.2 | NB05, NB07 | Model D test Macro F1 is 0.6586 in NB05 and NB07 Ablation 4, but 0.6603 in NB04. Same hyperparameters, different run. | Fix text | Use 0.6603 throughout, or label the 0.6586 run explicitly. |
| 2.3 | NB07 | Ablation 5 says Macro F1 "decreases monotonically" with PCA components. NB05 shows 0.6501 → 0.6515 from 150 to 200. | Fix text | Remove "monotonically". |
| 2.4 | NB11 | Router baseline auto-match failed (columns are `strategy` and `macro_f1`). The fallback 0.6735 was used. The value is correct but the load is not. | Fix text | Match on `strategy` containing "uncertainty" or hard-code with a comment. |
| 2.5 | NB11 | Optuna (+0.0070) is labelled a "marginal win". Its gain is smaller than the bootstrap std (0.0079) and it does not beat the router. | Fix text | Describe it as within noise. |
| 2.6 | NB09 | Verdict says "Class balance IMPROVED". The positive rate fell from 71.8% to 68.5%, which is a change in class mix, not an improvement. | Fix text | Replace "IMPROVED" with a neutral description. |
| 2.7 | NB16 | Random-split baseline is hard-coded (0.6690, 0.5172, 0.7394, 0.7385). Correct NB04 values are 0.6603, 0.5214, 0.7383, 0.7172. | Re-run | Load from `tier_ablation.csv`, then re-run (see 1.1). |
| 2.8 | NB16 | Delta −0.0252 vs −0.0165 depends on which baseline is used. Neither is valid until both runs use the same parameters. | Re-run | Re-run temporal and random splits with the same current parameters. |
| 2.9 | NB13 | Learning rate for the tuned MLP is 0.000124, which may be too low for 500 iterations (possible under-training). | Verify | Re-run with a higher learning-rate range or more iterations. |
| 2.10 | NB13 | MLP uses SMOTE; NB03 models use class weights. The comparison is not like-for-like. | Fix text | State the difference in the paper. |
| 2.11 | NB13 | Section 6 table hard-codes NB03 CV values. Fine, but it mixes CV and test figures in one table. | Fix text | Label the columns clearly. |
| 2.12 | NB12 | Bootstrap compares two separate CIs. A paired bootstrap of the difference would test the router's gain directly. | Verify | Add a paired bootstrap of (router − Model D). |
| 2.13 | NB17 | LIME uses 200 samples and 10 games. Top words include stop-words ("is", "of", "a", "in"). The explanations are weak evidence. | Fix text | Present the category counts as the main evidence. Describe LIME as illustrative only. |
| 2.14 | NB06 | Model E's top feature is `cat_Steam_Cloud`. It may be a data artefact. | Verify | Check whether it is a real signal before quoting it. |
| 2.15 | NB03 | Summary says "further improvement beyond ~0.72 macro F1 requires SBERT", but the results are 0.66. | Fix text | Remove or correct the claim. |
| 2.16 | NB14 | PCA transform timing has std 2.02 ms against a mean of 0.29 ms, so the mean is unstable. | Fix text | Report it as "negligible, timing noisy". |
| 2.17 | Steam EDA | Steam ≥100-review count is 22,803 here and 20,383 in NB01. Positive share is 69.3% (at ≥0.75) here and 71.8% in NB01. | Decide | Confirm the review definition and label formula used in the paper. |
| 2.18 | Steam EDA | 99.1% of project raw IDs appear in `games.csv`. It is not an independent second dataset. | Fix text | Do not present it as external validation of the "single dataset" criticism. |
| 2.19 | Steam EDA | Developer clustering: 76.5% of developers have one game, but the largest has 232. The project's random split does not group by developer. | Verify | Test a developer-grouped split (as the Play Store track does). |
| 2.20 | Steam EDA | Recommendations (AUC 0.612), Peak CCU (0.605) and review count (0.591) are post-launch. | Verify | Confirm none are in the project's feature set. NB01 excluded them. |
| 2.21 | NB15, NB17 | Column headers print "%%" literally (NB15 Sec 6, NB17 Sec 5). | Re-run | Use a single `%` in the f-string, or `%` for `.1f%%`. |
| 2.22 | NB15 | Summary wording has placeholders [X], [Y] and "[reason based on your actual results]". | Fix text | Fill in after re-running. |
| 2.23 | Play Store model | "Reading the results" section is unfilled. | Fix text | Fill in using the results in 4.3. |
| 2.24 | Play Store model | Notebook says it compares against the majority-class baseline, but only prints accuracy. The macro F1 of always predicting "well received" is 0.375 (my calculation). | Fix text | Compute and print the baseline. |
| 2.25 | Play Store model | Temporal test window is short (about 15 months, 21,505 games). | Verify | Report as a limitation. |
| 2.26 | Play Store follow-up | Drift check: the newest bucket (<6 months) has the smallest listing-field gain (+0.025). The interval overlaps the older buckets at their edges. Age is confounded with release era (3+ years = 55% of games). | Fix text | Keep the notebook's "inference, not proof" caveat. Describe the evidence as weak. |
| 2.27 | NB01 to NB17 (general) | Several headers say "Key results: *(fill in after running)*" (NB02, NB03, NB04). | Fix text | Replace with actual results or remove. |
| 2.28 | NB04 | Summary says "Direct routing performs best". Check against the Sec 8 Direct vs Confidence output before quoting. | Verify | Confirm. |

---

## 3. Data-preparation and leakage notes

| # | Notebook | Issue | Status | Fix |
|---|---|---|---|---|
| 3.1 | Play Store prep | Medians and caps are computed on all labelled games, not only the training part. Acknowledged as a known limit. | Fix text | Keep the stated limitation. Effect is small. |
| 3.2 | Play Store prep | Released date is missing for 3.1% of rows. Any temporal split must drop or flag these. | Verify | Handle explicitly in the temporal split. |
| 3.3 | Play Store prep | Ads and in-app purchases are June 2021 listing values, not launch values. | Fix text | Keep the caveat in the paper. |
| 3.4 | Play Store prep | Label uses post-launch ratings. The rating count is used as a filter, not as an input. Consistent with the Steam design. | Verify | None needed beyond the note. |
| 3.5 | Play Store model | `free` adds nothing once price is in the model (permutation importance 0.000). | Fix text | Mention the redundancy, or drop `free`. |
| 3.6 | Play Store EDA | Snapshot is June 2021. Steam is 2025–2026. The two periods differ. | Fix text | Do not compare results as if they were the same period. |
| 3.7 | Play Store EDA | 3.1% of released dates missing, 3.2% size missing. | Verify | Both are handled in prep. Confirm the counts match the cleaned file. |

---

## 4. Decisions the user needs to make

| # | Topic | Options | Blocks |
|---|---|---|---|
| 4.1 | Are Educational and Music apps games? | (a) Include (16 categories, 109,363 rows). (b) Exclude (14 categories, 102,215 rows). | The Play Store dataset, all Play Store results, and the audit population. |
| 4.2 | Which Play Store game definition is intended? | EDA (375,996), prep without Sports (303,003), prep with Sports (350,486), or audit (121,705 with ≥50 ratings, 16 categories). | Play Store counts in the paper. |
| 4.3 | Steam review threshold and label formula | 100 reviews with 75% label (NB01, 20,383 games) or EDA definition (22,803 games, 69.3%). | Steam counts and positive rate in the paper. |
| 4.4 | Should Sports apps be included in the Play Store dataset? | Keep excluded (current default) or include after the audit. | Depends on the audit (see 5.1). |
| 4.5 | Should the Steam project test a developer-grouped split? | Yes (matches the Play Store track) or keep random. | Steam leakage claim (see 2.19). |

---

## 5. Not yet done

| # | Item | Status | Needed |
|---|---|---|---|
| 5.1 | Play Store game audit, Part B | Not run. `game_audit_filled.csv` does not exist. | Fill `is_game` (1 / 0 / ?) in `game_audit_sample.csv`, save as `game_audit_filled.csv`, and run Part B. |
| 5.2 | Play Store name rule for Sports | Untested. | Tested by Part B. |
| 5.3 | Re-runs: NB04 (routing file), NB11 (Experiments 3 and 5), NB12 (summary), NB13 (comparison values), NB14 (rate), NB15, NB16, NB17 (text) | Not re-run. | See Section 1 and 2. |
| 5.4 | `playstore_data_preparation` | Listed for batch 6 but not received. | Send it, or confirm it is the same as `playstore_1_prepare_dataset`. |
| 5.5 | Paired bootstrap for router vs Model D | Not run. | Optional. Strengthens the router-gain claim (see 2.12). |

---

## 6. Cross-notebook value conflicts (summary)

Full table in `claude/notebook_map.md`. Key rows:

| Value | Correct / use | Wrong or stale |
|---|---|---|
| Model D test Macro F1 | 0.6603 | 0.6690 (NB12, NB13, NB15, NB16, NB17), 0.6586 (NB05, NB07 Abl. 4), 0.6572 (NB10 original run) |
| Router Macro F1 | 0.6735 | 0.6796 (NB11, NB12, NB13), 0.6761 (NB12, NB17) |
| Router gain over Model D | +0.0132 | +0.0106 (NB12), +0.0071 (NB17) |
| Model E routed games | 1,252 (30.7%) | 953 (23.4%) in NB12, NB14, NB17 |
| Model E standalone (full test) | 0.6485 | 0.6622 (NB05 subset, NB11 baseline) |
| Model D bootstrap CI | [0.6455, 0.6747] | [0.6531, 0.6840] (NB12 text) |
| Winning hyperparameters | depth 4, lr 0.1, iter 1000, l2 5, spw 0.5 | depth 8, lr 0.05, l2 3 (NB15, NB16 and NB04 Sec 4 text) |
| Routing savings vs always-E | ≈64% (recomputed at 30.7%) | 71.5% (NB14, at 23.4%) |
| Play Store always-majority macro F1 | 0.375 (my calculation) | "about 0.5 or lower" (not computed) |
| Play Store well-received rate | 59.8% (14 categories) or 60.0% (16 categories) | Depends on the dataset version (see 1.16) |

---

## 7. Suggested order of work

1. **Check `src/config.py` `CATBOOST_PARAMS`** against `03_winner_hyperparameters.json` (fixes 1.1 and the NB15/NB16 values, 2.7, 2.8).
2. **Decide the Educational and Music question** (4.1), then regenerate the Play Store dataset under a distinct name (1.16).
3. **Re-run in this order:** NB15, NB16, NB14 (rate), NB11 (Experiments 3 and 5), NB04 (routing file overwrite).
4. **Fix the summary text** in NB12, NB13 and NB17 using output values (1.2, 1.4 to 1.6, 1.8).
5. **Run the Play Store audit** (5.1), then finish the Play Store model's results section (2.23, 2.24).
6. **Address the unverified items** (Section 2 "Verify" rows).
