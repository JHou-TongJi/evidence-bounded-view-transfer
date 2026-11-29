# Publishing this repository

Step-by-step instructions for putting the code on GitHub, keeping it in step
with the manuscript, and archiving a citable snapshot. The repository lives at

    https://github.com/JHou-TongJi/evidence-bounded-view-transfer

and the manuscript cites exactly that address in its Data Availability
Statement and in Appendix A.

---

## 0. Before anything is pushed: three checks

**Licence.** The code and configuration are Apache-2.0 (`LICENSE`). That does
not cover the NCore dataset, anything derived from it, or the 2D Gaussian
Splatting code. `README.md` and `third_party.md` already say so; do not weaken
that wording.

**What must never be committed.** `.gitignore` already blocks `*.docx`, `*.pdf`,
`*.ply`, `*.ckpt`, `*.pth`, `*.safetensors`, `env.local` and `.env`. Beyond that,
do not add: source images, LiDAR, calibration or trajectories; trained weights
or Gaussian scene assets; the full per-frame PNG sequences; the full-resolution
videos or representative frames. The data-compliance statement
(`docs/data-compliance.md`) is the authority.

**Secrets and local paths.** The evidence JSON files contain absolute paths from
the original workstation (`/data/...`, `/home/...`). They name no credentials, but
if you would rather not publish them, rewrite them *before* regenerating
`evidence/checksums.sha256`, never after.

```bash
# Look for anything that should not be public.
git grep -nE "(password|secret|token|api[_-]?key)" -- . ':!*.md' || echo "clean"
git ls-files | grep -E "\.(docx|pdf|ply|ckpt|pth)$" || echo "no blocked file types tracked"
```

---

## 1. One-time setup

Install Git and create the account that owns the repository
(`JHou-TongJi`). Then, once per machine:

```bash
git config --global user.name  "Jue Hou"
git config --global user.email "your-github-email@example.com"
```

**Authenticate.** GitHub no longer accepts account passwords for `git push`.
Use one of:

- **Personal access token (simplest).** GitHub → Settings → Developer settings →
  Personal access tokens → *Fine-grained tokens* → *Generate new token*. Give it
  access to this one repository with **Contents: Read and write**. Copy the token
  once; it is not shown again. When `git push` asks for a password, paste the
  token. Do not paste it into a file in the repository.
- **SSH key.** `ssh-keygen -t ed25519 -C "your-github-email@example.com"`, add
  `~/.ssh/id_ed25519.pub` under Settings → SSH and GPG keys, then switch the
  remote: `git remote set-url origin git@github.com:JHou-TongJi/evidence-bounded-view-transfer.git`.
- **GitHub CLI.** `gh auth login` and follow the prompts.

---

## 2. First publication (the repository does not exist yet)

Skip to step 3 if the repository is already on GitHub, which it currently is.

1. On GitHub: *New repository* → name `evidence-bounded-view-transfer` →
   **Public** → leave "Add a README", ".gitignore" and "licence" **unticked**
   (the repository already has them) → *Create repository*.
2. In the project folder:

```bash
cd evidence-bounded-view-transfer
git init -b main
git add .
git status                      # read this list before committing
git commit -m "Initial release: renderer, rig configs, evidence and audit"
git remote add origin https://github.com/JHou-TongJi/evidence-bounded-view-transfer.git
git push -u origin main
```

---

## 3. Publishing changes to the existing repository

This is the case that applies now. The repository is live; this folder holds
four additions (`tools/verify_claims.py`, `CITATION.cff`, `PUBLISHING.md` and the
README section below).

```bash
cd evidence-bounded-view-transfer

git fetch origin
git status -sb                  # must say: main...origin/main  (not "behind")
git pull --ff-only              # bring in anything pushed from elsewhere

python tools/verify_claims.py   # must print: PASSED: all N checks ...

git add tools/verify_claims.py CITATION.cff PUBLISHING.md README.md
git status                      # only the files you meant to add
git commit -m "Add the claim audit, citation metadata and publishing guide"
git push origin main
```

`git pull --ff-only` refuses to create a merge commit, so if it fails the remote
has diverged from your copy and you should stop and look rather than force it.
Never use `git push --force` on this repository: the paper cites it, and
rewriting history would silently change what a reader fetches.

---

## 4. Verify the published copy

Do this from a clean directory, because that is what a reader will do:

```bash
cd "$(mktemp -d)"
git clone https://github.com/JHou-TongJi/evidence-bounded-view-transfer.git
cd evidence-bounded-view-transfer
sha256sum -c evidence/checksums.sha256     # every line: OK
python tools/verify_claims.py              # PASSED
```

Then open the repository page and confirm that the README renders, the Apache-2.0
badge shows, and `demo/` plays. If the clone cannot reproduce the numbers in the
paper, fix the repository before submitting the paper, not after.

---

## 5. Keep the paper and the repository in step

The manuscript makes three promises about this repository, and each is
mechanically checkable:

| Paper says | Repository provides |
|---|---|
| Every reported value is regenerated from the released evidence | `python tools/verify_claims.py` recomputes the pooled figures from per-view and per-camera rows, not from stored totals |
| Evidence files carry checksums | `sha256sum -c evidence/checksums.sha256` |
| The source recording and trained weights are not redistributed | `.gitignore` plus `third_party.md` |

Whenever a number in the manuscript changes, change `tools/verify_claims.py` in
the same commit. If the evidence changes, regenerate the checksums:

```bash
( cd . && sha256sum evidence/* | grep -v checksums.sha256 > evidence/checksums.sha256 )
python tools/verify_claims.py
```

The access date in the paper ("accessed on 1 September 2026") should be updated to
the date the final repository state was verified.

---

## 6. Tag a release and archive it (recommended before submission)

A branch can change; a tagged release cannot. Reviewers and readers should be
pointed at something fixed.

```bash
git tag -a v1.0.0 -m "Release accompanying the Vehicles submission"
git push origin v1.0.0
```

Then on GitHub: *Releases* → *Draft a new release* → choose `v1.0.0` → publish.
To get a DOI, sign in at <https://zenodo.org> with GitHub, enable this repository
under *GitHub* settings, and publish the release; Zenodo archives it
automatically and issues a DOI. Put that DOI into `CITATION.cff` (the commented
`doi:` line) and cite it in the paper next to the URL:

> The renderer, ... are openly available at
> https://github.com/JHou-TongJi/evidence-bounded-view-transfer (release v1.0.0,
> archived at https://doi.org/10.5281/zenodo.XXXXXXX) under the Apache-2.0 licence.

MDPI journals encourage a persistent identifier for supplementary code, and a DOI
survives the repository being renamed or deleted.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `remote: Invalid username or password` | You used the account password. Use a personal access token (step 1). |
| `Updates were rejected because the remote contains work that you do not have` | The remote moved. `git pull --ff-only`, re-run the audit, push again. Do not force. |
| `failed: unable to unlink ... index.lock` | A previous git command died. Confirm no git process is running, then delete `.git/index.lock`. |
| A file over 100 MB is rejected | GitHub's hard limit. It should not be here; check `git ls-files -z \| xargs -0 du -h \| sort -h \| tail`. Weights and videos belong outside the repository. |
| `sha256sum -c` reports a mismatch | An evidence file changed after the manifest was made. Regenerate the manifest (step 5) only if the change was intended. |
| README images or links 404 | Links must be relative (`evidence/...`), not absolute local paths. |
