# Sync the report with Overleaf

Run from the repository root on the configured branch. Sync runs on demand.
Start with a clean, up-to-date checkout and check the direction before writing.

```sh
git pull --ff-only
python3 scripts/sync_report.py status
```

**Overleaf edits** — Run `python3 scripts/sync_report.py pull`. Review
`git diff --cached -- report`. Rebuild the PDF if needed, then commit the
changes, run `python3 scripts/sync_report.py init` to record the match, and
`git push` to publish to GitHub. Finish this before making further local edits.

**Local edits** — Commit the source changes in `report/` and push your branch
to GitHub. Run `python3 scripts/sync_report.py push` to copy the committed
sources to Overleaf. This includes additions and deletions. The script excludes
the compiled `main.pdf` and `.gitignore`. Keep build products in `report/build/`.
Only regular source files belong in the synced tree. Hidden paths, executable
files and symlinks will stop the sync.

**Both changed** — The script stops. Inspect the fetched snapshot with
`git diff HEAD:report refs/overleaf/report-tip` (expect the local PDF and
ignore file to differ). Reconcile both copies manually, commit, and run
`init` once they match. No force push is needed.

## First setup in another checkout

Use a dedicated checkout for each project. Copy the URL from Overleaf's
Integrations → Git panel. Keep the token in your credential manager.
Run these commands when the sources match.

```sh
git config --local report.branch rishabh/av-timing-vlm-sweep
git config --local report.url https://git@git.overleaf.com/PROJECT_ID
python3 scripts/sync_report.py init
```

Replace PROJECT_ID with the private project ID. Enter an Overleaf Git token
at the password prompt. The project URL and sync baseline stay in local Git
metadata. Ordinary GitHub pushes leave them out.
