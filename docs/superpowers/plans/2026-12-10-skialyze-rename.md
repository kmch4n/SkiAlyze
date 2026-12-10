# SkiAlyze Rename Implementation Plan

> **For agentic workers:** Use `superpowers:executing-plans` to execute this plan task by task. Checkboxes track progress. Repository `AGENTS.md` takes precedence: do not commit, push, or create a PR without an explicit request.

**Goal:** Complete the SkiSense-to-SkiAlyze rename across the repository's product copy, Python identifiers, configuration, contracts, tests, and GitHub repository metadata, and replace the current README with a concise English-only introduction without changing pose-analysis behavior.

**Architecture:** Proposed approach: rename the package to `src.skialyze` and the configuration namespace to `SKIALYZE_`; temporarily accept old environment keys but make Python import and exception names a documented breaking change. Confirm this migration policy in the specification gate before implementation. Update canonical specifications before executable code, then tests, implementation, user documentation, and repository metadata.

**Tech Stack:** Python 3, `unittest`, Markdown, GitHub Actions, GitHub repository settings.

**Spec:** Update `docs/spec/system-overview.md`, `docs/spec/cli-and-configuration.md`, `docs/spec/output-and-failure-semantics.md`, and affected `docs/spec/web/` contracts before runtime edits; follow `docs/spec/change-protocol.md`.

## Global Constraints

- Repository name `kmch4n/SkiAlyze` already exists; this plan does not rename it again or change external profile pages.
- Use `SkiAlyze` in product copy, `skialyze` in package/import names, and `SKIALYZE_` for primary environment variables.
- Keep `run.py` and `compare.py` entry points, output artifact filenames, model choices, scoring, and inference behavior unchanged.
- Keep `.env` ignored. Do not print secrets or alter the user's local `.env` automatically.
- English in `README.md`, future user-facing guidance, `docs/spec/`, code, comments, and GitHub About. Remove `README_ja.md` and its current links; existing Japanese historical/operational documents may remain unlinked and are outside this rename's translation scope.
- Preserve historical evidence as history; update current instructions and repository links to the canonical URL.
- Leave unrelated untracked `.claude/launch.json` and `poc/` untouched.

## Review Focus

- Under the proposed migration policy, only an old `SKISENSE_` key is set: its value is used and one deprecation warning is emitted for that setting.
- Under that policy, both namespaces are set: a nonblank `SKIALYZE_` value wins; an invalid new value produces its normal error/default and never falls back to the old value.
- Under that policy, a blank new key with a nonblank old key uses the old value; a blank old key is unset.
- `.env` and process-environment combinations: keep the existing `python-dotenv` precedence and apply the namespace rule to the effective environment.
- If a Web workspace implementation or existing `%LOCALAPPDATA%\SkiSense` data is found, plan its migration before adopting a new path; never silently hide old data.

---

### Task 1: Define the accepted rename contract

**Files:** Modify `docs/spec/README.md`, `docs/spec/system-overview.md`, `docs/spec/cli-and-configuration.md`, `docs/spec/output-and-failure-semantics.md`, `docs/spec/web/product.md`, `docs/spec/web/architecture-and-api.md`, `docs/spec/web/analysis-data-and-media.md`, `docs/spec/web/review-workspace.md`, `docs/spec/web/delivery-and-verification.md`, `docs/spec/web/alpha-implementation-contract.md`, `docs/spec/web/alpha-ui-contract.md`, `docs/spec/web/alpha-openapi.yaml`, `docs/spec/web/alpha-schema.sql`, `docs/spec/web/alpha-implementation-plan.md`, and `docs/spec/verification-matrix.md` where their current contracts mention the old name. Inspect other `docs/spec/` files for active name references.

**Deliverable:** A reviewable spec diff that distinguishes observed old names, accepted new names, historical records, compatibility, and actual verification.

- [ ] Record the current `main` SHA and inventory all tracked old-name paths and occurrences; inspect the existing configuration and import tests. Run the existing focused config/import/CLI tests and save their command, result, and expected output/exit behavior as the pre-rename baseline.
- [ ] Present the proposed environment precedence/deprecation policy and the no-alias Python import migration for owner agreement. Decide an explicit end condition for old environment keys (for example, through the next named release) and record the accepted choice in the spec before code.
- [ ] Define the accepted policy's exact behavior for `POSE_BACKEND_ERROR`, all parsers, blank/invalid values, and CLI overrides.
- [ ] Define Web alpha's future default as `%LOCALAPPDATA%\SkiAlyze` and its cookie as `skialyze_session`. First check whether workspace code or data actually exists; if so, require a concrete migration before switching paths. Otherwise update the future contract only. Keep the SQLite schema and `results.json` payloads unchanged unless an exact field contains the product name.
- [ ] Define acceptance checks for normal/fast video, image, comparison, all backends, and Web media imports as namespace smoke checks; the rename must not change their data or calculations. Add/update verification-matrix rows and tests named by those rows.
- [ ] Review the spec diff before editing Python source. Resolve any incompatible existing contract first.

### Task 2: Write regression tests for the new names and migration

**Files:** Add focused assertions to `tests/test_config_parsing.py`, `tests/test_backend_config_error.py`, `tests/test_package_imports.py`, and `tests/test_compare_cli.py`. Create a focused rename test module only if existing modules cannot own the assertions; include its `Contracts:` line. Update the remaining `tests/test_*.py` patch/import targets during Task 3.

**Deliverable:** Focused failing tests that describe the accepted contract, followed by passing tests after Tasks 3–4.

- [ ] Add focused tests for new-only, old-only, both, blank-new, invalid-new, and `.env`/process combinations; assert exact warnings and the backend error hint under the accepted migration policy.
- [ ] Add focused tests for lightweight `src.skialyze` import, lazy exports, `SkiAlyzeError` handling, and CLI display/help. Leave unrelated old mock patch targets intact for the initial red run.
- [ ] Run focused tests before implementation and record the expected failures. Do not loosen unrelated assertions to obtain a pass.

### Task 3: Rename the Python package and runtime names

**Files:** Move tracked `src/skisense/**` to `src/skialyze/**`; modify `run.py`, `compare.py`, `src/skialyze/errors.py`, `src/skialyze/config.py`, all affected internal imports, `requirements.txt` comments, and test imports/patch targets.

**Deliverable:** New canonical imports and error names, with the same CLI entry points and processing behavior.

- [ ] Rename the package directory and `SkiSenseError` class; change internal imports, external entry points, and all remaining test mock patch targets without changing inference code or output names.
- [ ] Implement one environment-key resolver used by all config parsers so `SKIALYZE_` takes precedence and `SKISENSE_` is a deprecated input only. Keep numeric, boolean, string, warning, and invalid-backend semantics as specified.
- [ ] Change user-visible CLI/HTML labels and backend error hints; run focused config/import/CLI tests to green.
- [ ] Run `python -m compileall -q run.py compare.py src tests` and the full `python -m unittest discover -s tests -v`; record dependency-related limits separately from failures.

### Task 4: Align docs, CI, and planned Web names

**Files:** Replace `README.md`, remove `README_ja.md`, and modify `AGENTS.md`, `.env.example`, `.github/workflows/unit-tests.yml`, `tests/test_docs_links.py`, relevant operational guides, and source-backed Web media documentation. Synchronize current GitHub links to `kmch4n/SkiAlyze`; the behavior-defining `docs/spec/` changes were made in Task 1.

**Deliverable:** New readers see one concise English README, an accurate quick start and output summary, one current product name, and a short old-name explanation.

- [ ] Use the `create-readme` guidance: lead with the real product value and existing previews, then concise capabilities, setup, commands, output, model limits, and spec links. Avoid decorative badges, invented claims, and a redundant License section.
- [ ] Add a short English rename note: the project was formerly called SkiSense and moved to SkiAlyze because similarly named projects/products exist. Do not imply a trademark dispute or legal finding. Remove `README_ja.md` and its links; leave existing Japanese historical/operational files unlinked.
- [ ] Replace current product references and examples with the new name; retain old names in dated as-is evidence, migration notes, and historical citations where needed.
- [ ] Update the Windows CI checkout path and environment key. Cross-check future Web UI, cookie, workspace, API title, and plan references against the Task 1 spec without claiming the Web app is implemented.
- [ ] Search tracked files case-insensitively for old names, classify every remaining hit as historical, compatibility, or missed rename. Run docs-link and traceability tests.

### Task 5: Update GitHub metadata and verify the migration

**Files/settings:** Git remote `origin`; GitHub repository About description/topics; no off-repository profiles.

**Deliverable:** The GitHub landing page and local checkout point to the renamed repository, with verified tests and a residual-old-name inventory.

- [ ] Confirm the authenticated hosting account is the owner's account, then update About to describe posture visualization and quantitative feedback accurately; review existing topics and change only obsolete ones. Do not create a new repository.
- [ ] Set local `origin` to `https://github.com/kmch4n/SkiAlyze.git`; verify fetch/push URLs without pushing.
- [ ] Re-run the full unittest suite and static checks, inspect `git diff --check`, README rendering/links, and `git status`. Compare deterministic test behavior with the Task 1 baseline; record any model/GPU tests not run.
- [ ] Report changed files, test results, compatibility limits, remaining historical `SkiSense` occurrences, and any Web workspace migration required by the Task 1 check. Stop before commit/push/PR unless explicitly requested.
