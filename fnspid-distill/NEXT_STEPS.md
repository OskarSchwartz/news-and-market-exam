# Finishing the paper (plan for 19-20 December 2026)

Deadline: **20 December 2026, 12:00.** All analysis is finished. Only writing is left.
The student writes the text; AI checks numbers and clarity against RESULTS.md.

If too ill to finish: report illness to the SDU study secretariat before the deadline and
check SDU's rules for illness during exams.

## Do these in order. Only look at the next one.

1. **Fix two sentences (5 min).**
   - "The goal is to train an LLM": Qwen *labels* the headlines; the small model is *trained* on those labels.
   - Scope: the 3,000 were *labelled* by Qwen, not trained on. The 20,000 were only used for the
     returns test. The full file has 13,057,514 rows; 2,076,544 is only those with a ticker in 2015-2019.
2. **Results: three short paragraphs**, one per table or figure (2-3 sentences each).
   - Accuracy: Qwen 75.0%, small model 70.3%, FinBERT 68.3%, always neutral 50.3%.
     Opposite-direction errors: 2 / 7 / 8. (`figures/fig_accuracy_speed.png`, already in the draft)
   - Speed and cost: small model about 230x faster than Qwen one at a time, about 5,000x in batches,
     1.2 MB, no graphics card. (`figures/table_speed_cost.md`)
   - Returns: no next-day signal for any model, even on 20,000 headlines (gaps above about 0.2 points
     ruled out). Strong link on the headline's own day (Qwen 4.1, small 3.4, FinBERT 2.7 points),
     so the labels capture news the market prices in the same day. (`figures/fig_return_gap.png`)
3. **Conclusion: about 5 sentences.** Answer the hedge fund: do not pay for LLM sentiment to
   predict next-day returns from headlines like these. If labels are needed anyway, the cheap
   distilled model gets most of the LLM's quality. Limitations: one annotator, no publication times.
4. **"How performance is measured": one paragraph.** Hand labels = test answers (300, never used
   for training or prompt changes); accuracy and macro-F1 with bootstrap intervals; relabelling
   agreement 92% (kappa 0.85); returns = outside check.
5. **Introduction: 3-4 sentences.** The question and the hedge-fund framing.
6. **Tidy-up.**
   - Title page: full name, SDU email, GitHub link, character count.
   - Delete the grading list at the end.
   - Appendix: the prompt, copied from `src/llm_prompt.txt`.
   - References: Dong et al. 2024 (FNSPID), Araci 2019 (FinBERT), Hinton et al. 2015 (distillation),
     Lopez-Lira and Tang 2023 (LLM sentiment and returns), Qwen3 technical report.
   - AI-use section: say specifically what Claude did (wrote code that the student checked and ran,
     suggested the acquisition rule, found two inconsistent test labels) and what the student did.
   - Before handing in: make the GitHub repository public, or give the examiner access.

Skip if short on time: long related work, extra analyses, a second annotator, polishing.

## Where the numbers are
- `RESULTS.md`: every result, in plain language.
- `CLAUDE.md`: decisions, data counts, limitations, warnings.
- `figures/`: the two figures and the speed-and-cost table.
