# NegBio rules used for the three selected findings

Source: the NegBio repository (ncbi-nlp/NegBio, CheXpert labeler, folder negbio/chexpert), master branch as fetched on 2026-10-19. Two things differ in the copy you run: the opacity mention list is the custom list below, and classify.py carries the modifier-inheritance patch. Verify your installed copy with the commands at the end.

## 1. How a state is assigned

1. A finding counts as mentioned in a sentence only if the sentence contains one of the finding's mention phrases (lists below). The match is on the phrase text, so wording that is not in the list is not seen.
2. For each mention, NegBio checks the sentence structure against the negation patterns, then the uncertainty patterns (Appendices A to C, written in plain wording). A matching negation pattern gives negated, a matching uncertainty pattern gives uncertain, and no match gives positive.
3. Across all mentions in the report, the aggregator rule is: if any mention is positive the report state is positive; otherwise uncertain beats negated; the state is not mentioned only if no mention phrase occurs at all.
4. The observation indicator o used in the study is 1 for positive, negated, and uncertain, and 0 for not mentioned.

## 2. Mention phrases

### Pleural effusion (stock list, 2 phrases)
- pleural fluid
- effusion

Note: "effusion" also matches "pericardial effusion" and "effusion" in any other organ. The review definition excludes pericardial effusion, so these reports will show as NegBio errors by design.

### Airspace opacity (custom list used in this study, 6 phrases)
- opaci
- airspace disease
- air-space disease
- air space disease
- infiltrat
- consolidat

Input text is normalized so that "air space" becomes "airspace" before NegBio runs. The stock list also contains scar, interstitial, reticular, wall thickening and similar phrases. They were removed because they are not part of the opacity definition used for the MeSH label and the review. "Lungs are clear" contains none of these phrases, so NegBio returns not mentioned for it.

### Cardiomegaly (stock list, 9 phrases)
- cardiomegaly
- the heart
- heart size
- cardiac enlargement
- cardiac size
- cardiac shadow
- cardiac contour
- cardiac silhouette
- enlarged heart

Not in the list, so not seen by NegBio: "heart enlargement", "cardiac and mediastinal contours", "heart and mediastinum", a bare "heart" without "the", and generic sentences such as "no acute cardiopulmonary abnormality".

## 3. Review rule

The review judges each report against the study definition: a statement counts when its subject is the finding or the structure the finding is about (heart size for cardiomegaly, lungs for opacity, pleural space for effusion). A statement about the whole chest or the whole study ("cardiopulmonary", "acute findings", "acute disease") is not a statement about the finding, so the state is not mentioned.

Each disagreement between you and NegBio is then classified automatically:
- list gap: you judged the finding mentioned and the report text contains none of the finding's phrases above;
- assertion error: the report contains a listed phrase and the states differ.

## Verify your installed copy

Terminal, inside the negbio37 environment:

    D="$(python -c 'import negbio, os; print(os.path.dirname(negbio.__file__))')/chexpert"
    for f in pleural_effusion cardiomegaly; do echo "== $f"; cat "$D/phrases/mention/$f.txt"; echo; done

The custom opacity list is in the negbio_tools folder, mention_phrases_custom/airspace_opacity.txt.


## Appendix A. Wording that makes NegBio assign the negated state (negation.txt)

In every line, XXX stands for the finding's mention phrase (for example "effusion"). The lines summarize what each NegBio rule looks for. A rule matches sentence structure, so the exact words can vary a little (for example "no" followed by an adjective before XXX). The rules themselves are dependency-graph patterns in the repository files named below and are not meant to be read directly.

- No definite XXX
- No obvious XXX
- XXX within normal limits
- XXX is/appears/are/appear/remain/remains (now, otherwise) normal/unremarkable
- XXX is/appears/are/appear/remain/remains (now, otherwise) within normal limits
- rather than XXX
- removal of XXX
- exclude XXX
- XXX has resolved
- there is no XXX
- without evidence|finding of|for XXX
- without development of XXX
- No development of XXX
- no evidence of|for XXX
- no focus of XXX
- no moderate to XXX
- no evidence of developing XXX
- no focal XXX
- XXX is previously demonstrated/visualized
- there is no NN to suggest/explain XXX
- no NN to suggest/explain XXX
- no area of XXX
- XXX is not enlarged
- XXX removed
- XXX is no longer seen
- without evidence seen for XXX
- normal/unremarkable appearance of XXX
- normal/unremarkable XXX | XXX is/appears normal/unremarkable
- XXX has/have cleared
- cleared XXX
- no obvious associated XXX
- XXX with interval resolution
- no XXX / general negative case

## Appendix B. Wording that makes NegBio assign the uncertain state, checked first (pre_negation_uncertainty.txt)

Same notation as Appendix A.

- cannot exclude some XXX
- XXX is not excluded
- no new XXX
- no new area of XXX
- cannot rule out XXX
- no evidence to rule out XXX

## Appendix C. Wording that makes NegBio assign the uncertain state, checked after negation (post_negation_uncertainty.txt)

Same notation as Appendix A. Lines that mention silhouette, cardiomediastinal, or heart size are rules about stable or borderline findings.

- Stable/unchanged silhouette/cardiomediastinal
- Silhouette/cardiomediastinal is stable|unchanged|not changed
- Silhouette/cardiomediastinal similar to prior
- Stable apparence of silhouette/cardiomediastinal
- XXX versus YYY
- May/might/would/could be XXX
- suspected XXX
- maybe due to XXX
- may/could represent/reflect/indicate/include XXX
- may/could represent/reflect/indicate/include the presence of XXX
- maybe secondary to XXX
- may be due to XXX
- could related to XXX
- may be compatible with XXX
- question left XXX
- differential diagnosis includes
- may be XXX
- XXX suspected
- Correlation for symptoms of XXX
- borderline heart size
- XXX could/might/may/possibly be present
- XXX is poorly evaluated
- XXX is incompletely evaluated
- XXX is not well visualized/evaluated
- obscuring the XXX | XXX is obscured | obscured XXX
- XXX could appear
- may be consistent/compatible with XXX
- correlate clinically for XXX
- correlate clinically for evidence of XXX
- XXX are not clearly seen
- possibly reflecting a XXX
- XXX was not appreciated
- XXX may|might|could (also) have this appearance
- vascular congestion
- pulmonary congestion
- indistinctness
- vascular prominence
- XXX or YYY
