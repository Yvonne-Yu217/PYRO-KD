# Team rating study: how to start it

Checked 9 December 2026. The five reviewer packages were built on 30 November
(`docs/EXPERIMENT_STATUS.md` on `feature/human-review-portal`). They sit in
Yvonne's private Burst folder, so only Yvonne can send them. Their contents were
not re-checked today. The rating tool's tests pass (15 Python, 6 JavaScript).

No ratings have been collected.

## 1. Message to Yvonne

> Can you send out the peer rating packages? They're on Burst in
> `/scratch/yy5919/pyro-human-review-20261128-v2/generated/`
> (`distribution-20261130`, or `reviewer-zips` if that one is incomplete).
> Only you can read that folder.
>
> Each of us should get only our own ZIP, about 4 GB. Downloading through the
> Burst OOD file browser and sharing each one from Google Drive with just that
> person would work. Please don't share the `coordinator-only` folder or open the
> study key before you've done your own ratings.
>
> Before sending, can you play a few of the mixed videos and check the narration
> is audible and starts at sensible times? Nobody has listened to them yet.

## 2. Message to the team

> We still have no human ratings of the descriptions. Each of us compares 24
> pairs: watch the original clip, then versions X and Y, score both on four
> criteria and pick one.
>
> Before anyone starts, please read the analysis plan ("Analysis of ratings" in
> `review/README.md`) and reply OK or say what to change:
> https://github.com/Yvonne-Yu217/PYRO-KD/blob/feature/human-review-portal/review/README.md#analysis-of-ratings
>
> Rate on your own and don't compare answers until everyone has submitted.
> Please send your exported JSON file to Yvonne by [date].

## 3. How to rate (each person)

1. Unzip your package (allow about 8 GB of disk).
2. In a terminal, inside the unzipped folder:

       python3 -m http.server 8000 --bind 127.0.0.1

3. Open <http://localhost:8000>. Your 24 items load automatically.
4. Score each version 1–5, flag overlaps, choose X, Y, Tie or Cannot assess, and
   save each review.
5. When all 24 are done, select **Export reviews** and send the JSON file.

Progress is stored in your browser, so use the same browser until you export.

## 4. After all five files arrive

Run `review/review_tool.py summarize` from a checkout of
`feature/human-review-portal`; the exact command is under "Collect results" in
`review/README.md`. Score results stay hidden until all 120 reviews are in.
The raters built the systems, so report the results as exploratory team
judgments.
