# SkillClone: Multi-Modal Clone Detection for Agent Skills

Detects clone relationships among agent skill files (`.md`) by reasoning
across three content channels simultaneously: YAML metadata, natural language
instructions, and embedded code blocks.

Based on [SkillClone](https://arxiv.org/abs/2603.22447) (Zhu et al., ASE
2026), which achieves **F1 = 0.939** with **4.2x higher Type-4 recall** than
flat text approaches.

## What it does

Given a directory of skill files (SKILL.md), SkillClone identifies pairs
that are:

- **Type-1** -- Near-identical copies (all channels >= 0.90)
- **Type-2** -- Cosmetic relabeling (uniform similarity +/- 0.20)
- **Type-3** -- Structural edits (asymmetric partial changes)
- **Type-4** -- Semantic clones (NL similar, code diverges or stripped
  -- the most security-relevant)

## Installation

```bash
git clone https://github.com/yeshao/skill-clone-detection.git
cd skill-clone-detection

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Find all clone pairs in a directory
python scripts/skillclone.py \
  --skills-dir /path/to/skills --recursive

# Find what is most similar to one specific skill
python scripts/skillclone.py \
  --query /path/to/my-skill/SKILL.md \
  --corpus-dir /path/to/skills \
  --top-k 10

# Security audit (lower threshold = more recalls)
python scripts/skillclone.py \
  --skills-dir ./skills --threshold 0.35 --format json

# Train custom weights from labeled pairs
python scripts/skillclone.py \
  --train pairs.csv --output weights.json
python scripts/skillclone.py \
  --skills-dir ./skills --weights weights.json
```

### Options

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
| `--weights FILE.json` | built-in           | Custom logistic weights (9 floats)            |

### Threshold guidance

- `0.35` -- high sensitivity (security audit; more recalls, more FP)
- `0.50` -- balanced precision/recall (default)
- `0.65` -- high-precision dedup (fewer but more confident results)

## How it works

1. **Decompose** -- parse each skill into YAML, NL, code, flat, struct
2. **Encode** -- per-channel TF-IDF + truncated SVD (d=256)
3. **Pre-filter** -- compute NL pairwise matrix; keep NL >= 0.10
4. **Feature assembly** -- 8 features per pair including interaction terms
5. **Logistic fusion** -- learned weights produce a clone probability
6. **Type tree** -- classify using present-channel min/max

## Requirements

- Python 3.9+
- scikit-learn >= 1.3.0
- numpy >= 1.24.0
- pyyaml >= 6.0

## License

[MIT](LICENSE)
