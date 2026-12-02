# Releasing and deployment

## Pipelines

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | Push to `main`, every PR, manual | Lint, format and strict types (including `actionlint`); core tests on Python 3.11–3.13; FEniCSx solver tests in conda; package build, `twine check` and a clean-venv wheel smoke test; strict docs build |
| `docs.yml` | Push to `main`, manual | Builds the MkDocs site and deploys it to GitHub Pages |
| `release.yml` | Push of a `v*` tag | Checks the tag matches `pyproject.toml`; builds; runs the test suite against the built wheel; attests build provenance; creates a GitHub Release with the artefacts; optionally publishes to PyPI |

There is no deployment of a running service yet. A Docker image for the inference API is
added with the API itself (roadmap Week 11).

**SHA-256 note.** This repository uses the SHA-256 object format. `actions/checkout` handles
it from **v7**; older versions fail at checkout. Dependabot keeps action versions current;
never pin checkout below v7.

## One-time setup

1. **GitHub Pages.** Settings → Pages → Build and deployment → Source: **GitHub Actions**.
2. **PyPI (optional, when ready to publish):**
   1. On pypi.org, add a *pending trusted publisher* for project `opencfd-ai`:
      - owner `Arkabrata`;
      - repository `OpenCFD-AI`;
      - workflow `release.yml`;
      - environment `pypi`.
   2. In GitHub, create the environment `pypi` (Settings → Environments). Add yourself as
      a required reviewer, so every upload needs a manual approval.
   3. Set the repository variable `PUBLISH_TO_PYPI` to `true` (Settings → Secrets and
      variables → Actions → Variables).

   No API token is stored anywhere: PyPI trusts the workflow's OIDC identity.

## Cutting a release

1. Make sure `main` is green.
2. Bump `version` in `pyproject.toml` and `CITATION.cff` in one PR, and merge it.
3. Tag the merge commit and push the tag:

   ```bash
   git switch main && git pull
   git tag -a v0.1.0 -m "v0.1.0"
   git push origin v0.1.0
   ```

4. Watch the **Release** workflow:
   - A tag that doesn't match `pyproject.toml` fails immediately.
   - Versions containing `a`, `b`, `rc` or `dev` become GitHub pre-releases.
5. If PyPI publishing is enabled, approve the `pypi` environment deployment.

Model checkpoints and datasets are **not** released through this pipeline. They will be
archived with a DOI (Zenodo or Hugging Face Hub), each with its own card (ADR-0006, ADR-0009).
