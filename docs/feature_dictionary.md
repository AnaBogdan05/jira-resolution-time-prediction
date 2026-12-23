# Feature dictionary

Every feature is computed in `src/03_features.py`. "At creation?" means the value is available when the issue is created, at time *t*.
Values marked **reconstructed** are recovered from `changelog.histories` (see `src/01_extract.py`). The dump stores only final field values.
Features in the **R** group (reconstruction-dependent) are removed together in an ablation (table T5). If the changelog is incomplete, for example for issues migrated from another tracker, their reconstruction may be wrong.

## A. Metadata

| Feature | Definition | At creation? | Group |
|---|---|---|---|
| `priority_ord` | Priority at creation (reconstructed), harmonised to 1 = Blocker … 5 = Trivial (`config.PRIORITY_ORDINAL`, D12); NaN if unset or "Not Evaluated" | yes (reconstructed) | Triage |
| `priority_unset` | 1 if priority at creation has no information | yes (reconstructed) | Triage |
| `priority_is_default` | 1 if priority at creation equals the instance's create-screen default ("Major", or "Major - P3" for MongoDB, "Not Evaluated" for Qt) | yes (reconstructed) | Triage |
| `type_code` | Issue type at creation, mapped to the dataset authors' thematic code (Bug Report, Task, …). Constant in the Bug-only scope | yes (reconstructed) | Triage |
| `n_components` | Number of components at creation | yes (reconstructed) | R |
| `n_labels` | Number of labels at creation | yes (reconstructed) | R |
| `n_affects_versions` | Number of "affects versions" at creation | yes (reconstructed) | R |
| `has_assignee` | 1 if an assignee was set at creation | yes (reconstructed) | R |
| `has_environment` | 1 if the environment field is non-empty at creation | yes (reconstructed) | Report |
| `len_summary` | Characters in the summary at creation | yes (reconstructed) | Report |
| `len_description` | Characters in the description at creation | yes (reconstructed) | Report |
| `n_words_description` | Whitespace tokens in the description at creation | yes (reconstructed) | Report |
| `has_code_block` | Description contains `{code}`, `{noformat}` or a fenced block | yes (reconstructed) | Report |
| `n_urls` | Number of URLs in the description | yes (reconstructed) | Report |
| `has_stacktrace` | Description matches a Java/Python stack-trace pattern | yes (reconstructed) | Report |
| `created_weekday` | Weekday of `created` (UTC) | yes | Time |
| `created_hour` | Hour of `created` (UTC; reporters' local time zones are not used) | yes | Time |
| `project_backlog` | Issues of the same project created before *t* and not resolved before *t* (any type, any resolution) | yes (history < *t*) | Context |
| `project_created_30d` | Issues created in the project in [*t* − 30 d, *t*) | yes (history < *t*) | Context |
| `project_prior_issues` | Issues created in the project before *t* | yes (history < *t*) | Context |
| `project_prior_resolved` | Fixed-like issues of the project resolved before *t* | yes (history < *t*) | Context |
| `project_prior_mean_log_hours` | Mean log1p(resolution hours) of those issues; NaN if none (replaces target encoding, D13) | yes (history < *t*) | Context |
| `reporter_prior_issues` | Issues created by the same reporter in the instance before *t* | yes (history < *t*) | Reporter |
| `reporter_prior_resolved` | Fixed-like issues by the reporter resolved before *t* | yes (history < *t*) | Reporter |
| `reporter_prior_mean_log_hours` | Mean log1p(resolution hours) of those issues; NaN if none | yes (history < *t*) | Reporter |

## B. Text

| Feature | Definition | At creation? |
|---|---|---|
| `text` | `summary + " " + description`, both at creation (reconstructed), with code blocks, URLs, images and Jira markup removed, truncated to the first 256 whitespace tokens | yes (reconstructed) |
| TF-IDF/SVD | 1–2-gram TF-IDF (max 20k features) → TruncatedSVD with 100 components, **fitted on the training split of each experiment** | yes |
| `emb_000…emb_383` | `all-MiniLM-L6-v2` sentence embedding of `text` (pre-trained, not fitted on our data) | yes |

## C. Never used as features (post-creation or target-derived)

`status_final`, `resolution`, `resolutiondate`, comments, number of changelog events, `*_changed` flags, `n_reopened`, final priority/type/components/labels/versions, assignee changes, Fix Version, attachments (not in the dump, D11), and the project after a move (1% of MariaDB issues moved project, flagged `moved_project`).

`n_reopened` is kept only for the threats-to-validity analysis.
