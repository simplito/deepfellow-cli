# Release Process

## Overview

Releases go through a Merge Request to `main`. The tag is pushed **after** the MR is merged, not before.

The tag goes on the merge commit of the release MR, by its SHA. If anything reached `main` after the release branch was created, do not merge: stop the release and decide the next step (step 6).

## Steps

1. Create a release branch from `main`:
   ```bash
   git checkout main && git pull
   git checkout -b release/0.9.0
   ```
2. Update `[Unreleased]` section in `CHANGELOG.md` — rename it to the new version with today's date, e.g. `## [0.9.0] - 2026-05-19`.
3. Update `version` in `pyproject.toml` and `uv.lock`.

   `uv.lock` stores the project version too. Change the `version` of the `deepfellow-cli` package in it by hand, to the same value as in `pyproject.toml`, and do not run `uv lock`: it also rewrites the `revision` line when the local uv writes a different one than the uv that last wrote the file. Check that `git diff uv.lock` shows that one line only.
4. Commit. The release MR must have exactly one commit, so put the whole release in this one (amend it if you need to change something):
   ```bash
   git commit -am "Release 0.9.0"
   git push origin release/0.9.0
   ```
5. Run the end-to-end tests of `server update`: the move from MongoDB to PostgreSQL (while the CLI does it), against the Server image this release ships with (or its release candidate), and the upgrade of the bundled services from installs of earlier releases:
   ```bash
   git fetch --tags
   DF_E2E_MIGRATION_TARGET_IMAGE=hub.simplito.com/deepfellow/deepfellow-server:<tag> DF_E2E_SERVICE_UPGRADE=1 just test tests/e2e/server --no-cov
   ```
   `--no-cov` because the 100% coverage threshold is for the whole suite: these tests alone fail it even when they pass. It needs a running Docker daemon, and for the Milvus on MinIO `minio/minio:RELEASE.2024-12-18T13-15-44Z` in the local Docker (MinIO no longer publishes it). A Server image newer than 0.43 must be in the registry (the migration tests skip a local one): the update goes through the newest 0.43 release, which the tests take from the registry. The tests of the bundled services take about half an hour once their images (several GB) are cached in the sandbox's volume, and longer on the first run, which pulls them. Go on with the release only if the tests pass: a skipped test counts as not run, so read the skip reasons in the summary (`-ra`), fix the cause and run it again. The one skip that is expected is the backup of a file over 8 GiB, which runs only with `DF_E2E_SERVICE_UPGRADE_LARGE_FILE=1`.
6. Open an MR targeting `main` and get it reviewed and merged via the GitLab UI.

   Before merging, check that nothing reached `main` after the release branch was created: the MR must not say the source branch is behind the target branch. Otherwise the merge commit, and so the tag, would ship those commits without the release MR pipeline and outside the release's changelog section. If something did, do not merge: stop the release and decide the next step.

   - Recreate the release branch from `main`: it brings those changes into the release and its changelog.
   - Or wait, if the release should not carry those changes.
7. After the MR is merged, tag its merge commit by its SHA. Do not `git pull` and tag the tip of `main`: it also includes anything merged after the release MR.
   ```bash
   glab mr view <IID> -F json | jq -r .merge_commit_sha
   git fetch origin
   git tag v0.9.0 <merge_commit_sha>
   git push origin v0.9.0
   ```
   `<IID>` is the number of the release MR from step 6.

CI picks up the tag and automatically pushes to [github.com/simplito/deepfellow-cli](https://github.com/simplito/deepfellow-cli).

## Tag format

Tags must match `v<major>.<minor>.<patch>` (e.g. `v0.9.0`). Only these trigger the GitHub push.

## Prerequisites (one-time setup)

Add a CI/CD variable in GitLab → Settings → CI/CD → Variables:

| Variable | Value |
|---|---|
| `GITHUB_MIRROR_TOKEN` | GitHub Personal Access Token with `repo` scope (classic) or `contents:write` (fine-grained) for `simplito/deepfellow-cli` |
