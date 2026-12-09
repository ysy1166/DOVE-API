# Data Collection and Filtering

This directory contains the standalone preprocessing pipeline used to collect,
filter, and convert performance examples into validated executable templates.
Raw credentials, database locations, model identifiers, and generated datasets
must remain outside version control.

## Pipeline

| Script | Responsibility |
| --- | --- |
| `collect_timing_pairs.py` | Extract paired timing examples and pseudonymize source IDs |
| `filter_pairs.py` | Validate timings, remove duplicates, and enforce a speedup threshold |
| `build_templates.py` | Generate and validate executable templates from curated records |

## Installation

```bash
python -m pip install -r DataCollect/requirements.txt
```

Copy `DataCollect/.env.example` to `DataCollect/.env` before running the scripts.
The scripts load that local file automatically. All example values are
intentionally empty.

## Database Privacy

`collect_timing_pairs.py` reads its SQLAlchemy connection URL only from
`DATA_DB_URL`; secrets cannot be passed through command-line arguments. The URL
is never printed or written to output. Raw post IDs are
not retained: `answer_id` and `question_id` are stable HMAC-SHA256 pseudonyms
derived with `DATA_ID_SALT`. Use a private random salt of at least 16 characters,
keep the same salt only when records must remain joinable, and never publish it.

The collector stores only pseudonymous IDs, extracted code expressions, and
timing measurements. It does not export database usernames, author profiles,
email addresses, server names, or complete post bodies. Recognized API-key
patterns inside extracted code are replaced with `REDACTED_API_KEY`.

```bash
python DataCollect/collect_timing_pairs.py \
  --max-id <exclusive-upper-id> \
  --output DataCollect/outputs/timing_pairs.csv \
  --overwrite
```

## Filtering

```bash
python DataCollect/filter_pairs.py \
  DataCollect/outputs/timing_pairs.csv \
  DataCollect/outputs/filtered_pairs.csv \
  --min-speedup 1.05
```

Filtering requires positive finite timings, distinct expressions, `t1 <= t2`,
and the requested minimum `t2 / t1` ratio. Exact duplicate records are removed.

## Template Construction

The model client uses `LLM_API_KEY`, `LLM_MODEL`, and optional `LLM_BASE_URL`.
No provider, relay address, credential, or concrete model identifier is stored
in source code. Input CSV records must contain a problem-summary column and a
private reference-expression column.

```bash
python DataCollect/build_templates.py \
  DataCollect/outputs/curated_records.csv \
  --output DataCollect/outputs/templates.csv \
  --summary-column summary \
  --reference-column ce1 \
  --template-column question_model
```

The construction prompt treats the reference expression as private guidance and
forbids reproducing it. Every response is rejected unless it contains exactly
one each of `<QUESTION_FILL>`, `<ANSWER_FILL>`, and `<EXPECTED_FILL>`, follows the
measurement/output contract, and compiles after placeholder substitution.

Before any model request, HTML markup is removed and recognized API keys,
emails, URLs, and user-specific local paths are replaced with neutral values.
The sanitized summary and reference expression are also written to the output
CSV, so the raw values are not propagated by this stage.

Generated templates must still receive human review before publication. In
particular, inspect representative inputs, equality semantics, dependency use,
resource bounds, and any text inherited from source material.
