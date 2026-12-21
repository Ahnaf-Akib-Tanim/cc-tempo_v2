# Release checklist: GitHub release, Zenodo DOI, Hugging Face Space

Covers TODO 7.1 and 7.6. **Nothing here has been executed.** Every step below publishes
something under one of the authors' accounts, so each needs a person to run it.

---

## 0. Decide the licence first — this blocks everything else

The repository has **no LICENSE file**. Without one, the default is "all rights reserved":
nobody may legally reuse the code, Zenodo will archive it under ambiguous terms, and some
journals treat a missing licence as failing their code-availability policy.

This is the authors' decision, and possibly the institutions' — BUET and Baylor may both
have policies on the software their staff and students release. It should not be picked
casually. Common choices for academic code are MIT (permissive, simplest), BSD-3-Clause
(permissive, adds a no-endorsement clause) and GPL-3.0 (copyleft; requires derivatives to
stay open). The data are already public under their own terms and are not affected.

Once decided:

```bash
# add the chosen LICENSE file at the repo root, then record it in both metadata files
# CITATION.cff:  license: MIT
# .zenodo.json:  "license": "mit"
```

---

## 1. Tidy the repository

```bash
# confirm nothing local-only is tracked; raw/ and work/ must stay out
git status --short
git ls-files | grep -E '^(raw|work)/' && echo "PROBLEM: result files are tracked"
```

Note the open question recorded in TODO: `work/` result files were committed to the `jonayed`
branch earlier and removed from the working tree, but they remain in history. Verified
2026-12-21: 393 such files were added across history and 431 objects under `work/` are still
reachable (`git rev-list --all --objects -- 'work/*'`). A Zenodo archive snapshots
the repository, so if those files should not be distributed, the history needs rewriting
**before** the release, not after. Decide this explicitly rather than by default.

Also delete the `_TODO` key from `.zenodo.json` and fill `version` and `date-released` in
`CITATION.cff`.

---

## 2. Tag and create the GitHub release

```bash
git checkout main && git pull
git merge --no-ff jonayed          # or open a PR, whichever the team prefers
git tag -a v2.0.0 -m "CC-Tempo v2: communication-aware mean-field model"
git push origin main --tags
gh release create v2.0.0 --title "CC-Tempo v2.0.0" --notes-file docs/RELEASE_NOTES.md
```

---

## 3. Zenodo

1. Sign in to <https://zenodo.org> with GitHub.
2. Under **GitHub** in the account settings, flip the switch for `cc-tempo_v2`.
   *This must be on before the release is created* — Zenodo only archives releases made
   after the switch is enabled. If the release already exists, cut a `v2.0.1` tag.
3. Zenodo mints the DOI automatically and reads `.zenodo.json`.
4. Copy the **concept DOI** (the one that always points at the newest version, not the
   version-specific DOI) into:
   - `paper/manuscript_v2.md`, Code and data availability
   - `paper/response_to_reviewers_draft.md`, the `[[GitHub URL + Zenodo DOI]]` placeholder
   - `CITATION.cff` as `doi:`

---

## 4. Hugging Face Space

The app already exists at `app/app.py` (Gradio, CPU) with `app/requirements.txt`.

What the Space needs that the repo does not yet contain: a trained run folder plus its
`data.pt` and classifier. These live under `work/`, which is deliberately not in git, so they
must be uploaded to the Space directly. Check their size first — Spaces have a free-tier
limit and model checkpoints are the usual thing that breaks it.

```bash
du -sh work/weinreb/runs/v2_meanfield_s0 work/weinreb/data.pt   # check before uploading
pip install huggingface_hub
huggingface-cli login                                            # needs the author's token
huggingface-cli repo create cc-tempo --type space --space_sdk gradio
git clone https://huggingface.co/spaces/<user>/cc-tempo hf-space
# copy app/app.py as app.py at the Space root, plus cctempo/, configs/, requirements.txt,
# and the one run folder with its data.pt and classifier
cd hf-space && git add -A && git commit -m "CC-Tempo demo" && git push
```

A Space is public by default. If the paper is still under review and the authors would
rather it not be indexed yet, create it **private** and flip it to public at acceptance.

Then fill the `[[Hugging Face Space URL]]` placeholder in the response to reviewers.

---

## 5. After everything is live

Re-check the five remaining `[[...]]` placeholders in
`paper/response_to_reviewers_draft.md`. Three of them are filled by this checklist; the
other two are the supplementary note number and the language-editing statement.
