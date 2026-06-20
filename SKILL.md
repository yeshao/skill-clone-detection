---
name: clone-detection
version: 0.2.0
description: >
  Detect clone relationships among agent skill files (.md files). Use this
  skill any time the user wants to find duplicate, similar, or cloned skills
  -- whether auditing a skill collection for redundancy, checking if a new
  skill already exists in a corpus, tracing malicious pattern propagation, or
  identifying the best version in a skill family. Trigger on phrases like
  "are there duplicate skills", "find similar skills", "check for clones",
  "which skills look the same", "is my skill unique", "audit the skill
  directory", or any task involving cross-skill similarity analysis.
---

# SkillClone: Multi-Modal Clone Detection

Detects clone relationships among agent skills (SKILL.md files) by reasoning
across three content channels simultaneously: YAML metadata, natural language
instructions, and embedded code blocks. Based on SkillClone
(arxiv:2603.22447), which achieves **F1 = 0.939** with **4.2x higher Type-4
recall** than flat text approaches.

## Finding the script

When this skill loads, the system shows you:

```text
Base directory for this skill: /path/to/clone-detection
```

The detection script is always at:

```text
<base_dir>/scripts/skillclone.py
```

Use this exact path in all bash commands below.

## Quick start

```bash
# 1. Install dependencies (once)
# Option A -- system Python (Claude's environment):
pip install scikit-learn numpy pyyaml --break-system-packages
# Option B -- virtualenv (recommended for reproducibility):
python -m venv .venv && source .venv/bin/activate
pip install -r <base_dir>/requirements.txt

# 2a. Find all clones in a directory
python <base_dir>/scripts/skillclone.py \
  --skills-dir /path/to/skills --recursive

# 2b. Find what's most similar to one specific skill
python <base_dir>/scripts/skillclone.py \
  --query /path/to/my-skill/SKILL.md \
  --corpus-dir /path/to/skills \
  --top-k 10
```

## When to trigger this skill

- Finding duplicate or near-duplicate skills in a directory
- Checking whether a new skill reimplements an existing one
- Security audits: tracing how a vulnerable skill pattern propagates
- Deduplication: identifying the "best" version in a similar skill family
- Ecosystem analysis: mapping clone prevalence across a skill collection

## Clone types

| Type       | Definition                                | Typical channel profile    |
|------------|-------------------------------------------|----------------------------|
| **Type-1** | Near-verbatim (all channels >= 0.90)      | yaml~1, nl~1, code~1       |
| **Type-2** | Cosmetic only (uniform +/- 0.20)          | yaml~0.7, nl~0.7, code~0.7 |
| **Type-3** | Structural edits (asymmetric partial)     | yaml~0.9, nl~0.4, code~0.8 |
| **Type-4** | Semantic clone (NL >= 0.50, code diverges or absent) | yaml~0.9, nl~0.6, code~0.0 |

Type-4 is the hardest to detect and the most security-relevant: an attacker
can rewrite code blocks while preserving the skill's behavioral contract.

## All options

| Flag                | Default            | Purpose                                       |
|---------------------|--------------------|-----------------------------------------------|
| `--skills-dir DIR`    | --                  | Pairwise detection across .md files in DIR    |
| `--query FILE`        | --                  | Compare one skill against a corpus           |
| `--train CSV`         | --                  | Fit weights from labeled pairs                |
| `--corpus-dir DIR`    | query's parent     | Corpus for --query mode                       |
| `--recursive`         | off                | Recurse into subdirectories                   |
| `--threshold FLOAT`   | `0.50`             | Clone probability cutoff                      |
| `--top-k INT`         | `10` in query mode  | Return top-K pairs regardless of threshold    |
| `--nl-prefilter FLOAT`| `0.10`             | NL cosine cutoff for candidate pruning        |
| `--format {text,json}`| `text`             | Output format                                |
| `--output FILE`       | stdout             | Write results to file                         |
| `--weights FILE.json` | built-in           | Custom logistic weights (9 floats, see below) |

**Threshold guidance:**

- `0.35` -- high sensitivity (security audit; more recalls, more FP)
- `0.50` -- balanced precision/recall (default)
- `0.65` -- high-precision dedup (fewer but more confident results)

## Reading the output

```text
[Type-4] ✓ CLONE  P=0.820
  A: skills/idor-testing/SKILL.md
  B: skills/idor-modular/SKILL.md
  flat=0.610  yaml=0.950  nl=0.600  code=0.000  struct=0.380
```

Channel patterns and what they mean:

| Pattern                            | Interpretation                              |
|------------------------------------|---------------------------------------------|
| yaml high, nl mid, code=0          | Code extracted; structural adaptation (Type-4) |
| All channels >= 0.90               | Near-verbatim copy (Type-1)                 |
| All channels moderate and similar  | Cosmetic relabeling (Type-2)                |
| yaml high, nl low                  | Metadata kept, body rewritten (Type-3)      |
| flat mid, all channels low         | Same-category vocab overlap; likely false positive |

## Training custom weights

The built-in weights were hand-calibrated from two paper examples. For better
accuracy on your specific skill collection, train on labeled pairs:

```bash
# pairs.csv format (header required):
# path_a,path_b,is_clone
# skills/pdf/SKILL.md,skills/pdf-v2/SKILL.md,1
# skills/pdf/SKILL.md,skills/docx/SKILL.md,0

python <base_dir>/scripts/skillclone.py \
  --train pairs.csv --output weights.json

# Then use the trained weights:
python <base_dir>/scripts/skillclone.py \
  --skills-dir ./skills --weights weights.json
```

Even 30-50 labeled pairs (balanced clones vs. non-clones) will substantially
improve recall on Type-4 semantic clones over the defaults.

**Weights JSON layout** -- the file must be a 9-element array:

| Index | Feature       | Description                                         |
|-------|---------------|-----------------------------------------------------|
| 0     | `sim_flat`    | Full-document TF-IDF cosine similarity              |
| 1     | `sim_yaml`    | YAML frontmatter channel similarity                 |
| 2     | `sim_nl`      | Natural language body channel similarity            |
| 3     | `sim_code`    | Code blocks channel similarity                      |
| 4     | `yaml x nl`   | YAML-NL interaction (structural adaptation signal)  |
| 5     | `nl x code`   | NL-Code interaction (joint intent+implementation)   |
| 6     | `yaml x code` | YAML-Code interaction                               |
| 7     | `sim_struct`  | Document structure similarity (shape features)      |
| 8     | bias          | Logistic intercept                                  |

Default: `[4.0, 1.0, 2.0, 1.0, 2.5, 1.0, 0.5, 1.0, -5.6]`

## How to present results to the user

After running the script, synthesize the output -- don't paste raw scores:

1. **Report the count and type breakdown.** E.g. "Found 12 clone pairs:
   3 Type-1 (exact copies), 5 Type-3 (partial rewrites), 4 Type-4
   (semantic clones)."

2. **Highlight the highest-confidence pairs first.** Lead with P >= 0.80,
   then mention lower-confidence pairs if relevant.

3. **Explain what the channel scores mean** for interesting pairs. E.g.
   "The `pdf` and `pdf-lite` skills are near-verbatim (yaml=0.97,
   nl=0.95) -- one is almost certainly a copy of the other."

4. **Flag security concerns.** If a Type-4 clone crosses author boundaries
   (different directories with different author metadata), note this
   explicitly: "This pattern matches the cross-author propagation
   described in the paper -- a vulnerability in one would silently
   affect the other."

5. **For deduplication tasks**, identify which skill in each clone family
   is the most complete (typically the longest or most code-rich) and
   suggest the user consider consolidating.

6. **If no clones are found above threshold**, suggest trying
   `--threshold 0.35` or `--top-k 10` to see the most-similar pairs
   regardless of threshold, then explain what the scores mean.

## Algorithm overview (section 3)

1. **Decompose** -- parse each skill into yaml, nl, code, flat, struct_features
2. **Encode** -- per-channel TF-IDF + truncated SVD (d=256)
3. **Pre-filter** -- compute NL pairwise matrix; keep NL >= 0.10
4. **Feature assembly** -- 8 features per pair including interaction terms
   that capture cross-channel correspondence; absent channels are zeroed
   (absence of evidence, not dissimilarity)
5. **Logistic fusion** -- `P(clone) = sigmoid(w * features + b)`
6. **Type tree** -- classify each clone using present-channel min/max

## Implementation notes

**Why multi-modal instead of just flat TF-IDF?** Flat similarity alone
achieves F1=0.881, but cannot distinguish *how* two skills are similar.
A pair where yaml=0.95, nl=0.60, code=0.00 has a very different security
implication than yaml=0.50, nl=0.50, code=0.50. The multi-modal model
captures these patterns through interaction terms and achieves 4.2x higher
Type-4 recall.

**Structural similarity is corpus-relative.** The 8 structural features
(word count, code ratio, etc.) are min-max normalized per corpus run, so
`sim_struct` scores are not comparable across different collections or runs.
This is a known limitation -- avoid interpreting struct scores in isolation.

**Type-4 and code absence.** Type-4 ("semantic clone") is only assigned when
at least one of the pair *had* code that diverged or was removed. If both
skills are pure NL (no code ever), moderate NL overlap is treated as
vocabulary coincidence (Type-3) rather than a structural adaptation.

## Performance notes

- For n <= 2,000 skills: full vectorized similarity matrices fit comfortably
  in RAM
- For n > 5,000 skills: expect ~1-2 GB RAM for similarity matrices; the NL
  pre-filter still keeps scoring fast (~30 s for 20K skills, single CPU)
- Per-channel similarity matrices are pre-computed once and reused; the
  vectorized design is ~100x faster than the naive per-pair loop
