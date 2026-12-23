"""Shared configuration for the pipeline. Every design choice here is logged in docs/decisions.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"
DOCS = ROOT / "docs"

MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "JiraReposAnon"
SEED = 42

# D7: selected instances (docs/data_selection.md). "Apache" is restricted to a project sample (D8).
INSTANCES = ["Qt", "MongoDB", "Sakai", "Spring", "MariaDB", "JiraEcosystem", "Apache"]

# D8: Apache is sampled by whole projects (random order, seed 42) until this many eligible bugs.
APACHE_TARGET_ELIGIBLE_BUGS = 30_000

# D6: resolutions counted as "resolved by a fix" (case-insensitive)
FIXED_LIKE = {"fixed", "done", "resolved", "complete", "completed", "implemented"}

# D5: issue types with code "Bug Report" in the authors' thematic analysis
THEMATIC_FILE = DATA_RAW / "datadef" / "jira_issuetype_thematic_analysis.json"
BUG_CODE = "Bug Report"

# D12: harmonised ordinal priority, 1 = most urgent (Blocker) ... 5 = least (Trivial).
# Values without information (Not Evaluated, Unknown, null) -> NaN + flag.
PRIORITY_ORDINAL = {
    # generic Jira scheme (Sakai, Spring, MariaDB, JiraEcosystem, most Apache projects)
    "Blocker": 1, "Critical": 2, "Major": 3, "Minor": 4, "Trivial": 5,
    # Apache variants
    "Urgent": 1, "High": 2, "Normal": 3, "Low": 4, "Not a Priority": 5,
    "P0": 1, "P1": 2, "P2": 3, "P3": 4, "P4": 5,
    # Qt
    "P0: Blocker": 1, "P1: Critical": 2, "P2: Important": 3, "P3: Somewhat important": 4,
    "P4: Low": 4, "P5: Not important": 5,
    # MongoDB
    "Blocker - P1": 1, "Critical - P2": 2, "Major - P3": 3, "Minor - P4": 4, "Trivial - P5": 5,
}
# Default value pre-selected by the instance's create screen (reporter did not choose).
PRIORITY_DEFAULT = {"Qt": "Not Evaluated", "MongoDB": "Major - P3"}  # others: "Major"
