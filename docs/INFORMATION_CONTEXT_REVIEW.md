# Development context probe review

The probe uses the frozen ten REFRAMED development clips. It compares direct
15-word descriptions with structured observations followed by compression,
using either four target frames or the same four plus four context frames.
Inference source is commit `73b19e7`; the original first evaluation is unchanged.

After both preparation and GPU jobs complete successfully, collect
`manifest.json`, `results.json`, `contact-sheets.json`, and every listed contact
sheet from the experiment directory. Verify each contact sheet's SHA256 against
the inventory before visual review. Retain all output failures.

Create the review sheet locally:

```bash
python scripts/review_information_context.py \
  --root outputs/information-value/context-probe-v1 \
  --output outputs/information-value/context-probe-review.json
```

Inspect every sheet and all four corresponding outputs. Record distinct,
informative target facts and the numbered target frames supporting each fact.
Use the same fact inventory for all variants of a case. Context frames can
clarify an entity but cannot establish that a context-only action occurred
within the target. Record unsupported assertions, visible events omitted from
the output, and facts lost during compression. A failed generation retains no
supported output facts. Empty lists mean none; null fields mean unreviewed.

The reviewer identity must state that this is agent visual review. Same-model
support judgments are secondary diagnostics. They do not fill the visual-review
fields automatically.

Generate the audit after reviewing every case:

```bash
python scripts/review_information_context.py \
  --root outputs/information-value/context-probe-v1 \
  --review outputs/information-value/context-probe-review.json \
  --output docs/information-value-results/context-probe-review-summary.json
```

The script rejects missing cases, altered inference text, unreviewed fields,
unsupported fact IDs, and facts supported only by context frames. It binds the
review to the inference results, manifest and contact-sheet inventory by SHA256.

For each alternative, a gain case retains at least one additional supported
target fact compared with direct4. A loss case drops at least one; a mixed case
counts in both. The development gate requires more gain cases than loss cases,
gains on at least three videos, no increase in unsupported-assertion cases,
and no increase in generation failures. All twenty systematic cases enter the
gate. Known regression cases are also summarized separately and cannot alone
qualify a method. Passing this gate supports a further controlled development
test of the selector; it does not establish held-out improvement.

Historical access interruption: on December 4 at approximately 22:44 UTC, deployment remained pending because
Burst HTTPS connections timed out and the local NYU VPN services were reported
disconnected. No phase-two batch job was submitted. The last observed first
matrix progress was 233/252 Video-MME answers without errors at 21:59 UTC;
completion must be checked after connectivity returns.


The context experiment subsequently completed: CPU57571 and A10057578 both
exited0:0. All24 contact sheets were hash-verified and visually inspected;
96 output rows and209 request fingerprints were verified. None of direct8,
dense4 or dense8 passes the20-case gate. See the canonical review and summary
in `docs/information-value-results/context-probe-review*.json`.

A same-image control uses inference source df18b10, context images first and
target images last, with timestamps and roles explicit. Use the same commands
with `--root outputs/information-value/target-order-v1` and
`--variants direct4 direct8 target_last8`. Copy the unchanged prior target facts
and reviews for direct4/direct8, then inspect every target_last8 output against
the same evidence. Passing still requires the original direct4 comparison;
improvement over direct8 alone diagnoses the ordering issue.


The input-order run57599 completed0:0 in3m32s after one configuration-stage
restart. All72 result rows and48 request fingerprints were verified. The
20-case direct4 comparison has2 gains/9 losses and11 unsupported-assertion cases
versus6, with zero failures; it fails the original gate. The exact-image
comparison against chronological direct8 has6 gains/2 losses. The unchanged
four-frame representation is retained; no held-out variant rerun is performed.
See `target-order-review.json`, `target-order-review-summary.json` and
`target-order-diagnostic.json` in the canonical results directory.
