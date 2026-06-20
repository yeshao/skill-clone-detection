# Skill Implementation Review: `clone-detection`

**Skill:** Multi-Modal Clone Detection for Agent Skills (arxiv:2603.22447)
**Reviewed:** `SKILL.md` + `scripts/skillclone.py`
**Verdict:** Well-implemented, technically rigorous. Suggestions below are
refinements on an already solid foundation.

**Note:** This review was subsequently challenged in a companion
[devil's advocate review](./skill-review-clone-detection-devil.md).
Some findings below are incorrect — see that document for corrections.

---

## Overall Assessment

This is a **well-implemented, technically rigorous** skill. The
implementation faithfully mirrors the paper (Zhu et al., ASE 2026,
arxiv:2603.22447), the documentation is excellent, and the vectorized
design is performant.

---

## Correctness / Logic Issues

### 1. `_clone_types_bulk` — Type-4 classification on absent code

```python
type4 = (~type1) & (~type2) & (s_n >= TAU2) & (~p_c | (s_c < TAU2))
```

The `~p_c` branch means: if code is absent in *either* skill, the pair
qualifies as Type-4 as long as NL >= 0.50. But two skills could simply
both lack code (e.g., pure-instruction skills) and have moderate NL
overlap from shared vocabulary.

**Suggestion:** Change `~p_c` to require code present in at least one
skill AND now dissimilar:

```python
code_diverged = p_c & (s_c < TAU2)
code_one_absent = ~p_c
type4 = (~type1) & (~type2) & (s_n >= TAU2) & \
       (code_diverged | code_one_absent)
```

> **Correction (devil's advocate):** The paper explicitly defines Type-4
> as including "absent." This is the security-relevant case the paper
> was designed to catch. Not a bug.

### 2. `_struct_sim_matrix` — L1 distance normalization

The structural feature vector mixes heterogeneous scales: `word_count`
(5-500), `code_ratio` (0-1), `description_len` (0-2000), etc. Min-max
normalizing per corpus means scores are relative to the *current* corpus.

**Suggestion:** Consider per-feature z-score normalization for cross-corpus
stability. At minimum, document this in SKILL.md.

> **Correction (devil's advocate):** The system is designed for
> single-corpus runs. Min-max is correct for the linear model with
> calibrated defaults. Z-score would break the working weights.

---

## Performance / Scalability

### 3. `_struct_sim_matrix` — temporary allocations

```python
for k in range(d):
    fk = struct_norm[:, k]
    result -= np.abs(fk[:, None] - fk[None, :]).astype(np.float32) / d
```

Claimed: 8 x 3.2 GB = 25.6 GB for n=20K.

**Suggestion:** Use single-pass broadcasting:

```python
diff = np.abs(struct_norm[:, None, :] - struct_norm[None, :, :])
result = 1.0 - diff.sum(axis=2) / d
```

> **Correction (devil's advocate):** Peak is one `(n, n)` matrix at a
> time (~1.6 GB), not cumulative. The suggested 3D tensor `(n, n, d)`
> would use *more* memory (12.8 GB). Leave as-is.

### 4. Query mode full n² matrices

In `--query` mode, only row 0 is needed but the full matrix is built.

**Suggestion:** Pass `query_indices` to skip non-needed rows.

> **Third-party verdict:** Valid but skip — complexity > benefit.

---

## Robustness / Edge Cases

### 5. YAML block regex edge cases

```python
_YAML_BLOCK = re.compile(r'^---\s*\n(.*?)\n---\s*\n?(.*)', re.DOTALL)
```

Fallback behavior (no YAML → full body goes to `nl`) is fine. Worth a
comment, not a code change.

### 6. `_tokenize_code` — camelCase splitting

```python
text = _CAMEL.sub(r' \1', code)  # camelCase → words
```

`HTTPSConnection` becomes `H T T P S Connection`. Suggested better regex:

```python
_CAMEL = re.compile(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
```

> **Devil's advocate:** Technically correct but practically irrelevant
> for TF-IDF cosine similarity. Simple regex is "good enough."

### 7. Training pairs silently dropped

```python
if p_a not in id_to_idx or p_b not in id_to_idx:
    continue
```

**Suggestion:** Track and report dropped pairs.

> **Correction (devil's advocate):** Warnings already exist in both
> `cmd_train` and `load_skills`. Finding was inaccurate.

---

## Code Quality / Polish

### 8. `score_pairs` does too much

Mixes computation, filtering, and formatting. Training function
duplicates feature assembly.

**Suggestion:** Extract `_assemble_features()` as a shared utility.

> **Devil's advocate:** 6 lines of trivial arithmetic. Over-engineering.

### 9. Missing `__version__` and `requirements.txt`

`--break-system-packages` in SKILL.md is a red flag for some systems.

**Suggestion:** Add `requirements.txt`, recommend venv.

> **Devil's advocate:** This is a skill script, not a published package.
> Cargo-culting.

### 10. No progress output for large corpora

Encoding takes noticeable time for n > 5K.

**Suggestion:** Add progress prints before/after encoding and scoring.

> **Devil's advocate:** Four progress prints already exist. Real
> bottleneck (SVD) can't be progress-barred without replacing sklearn.

---

## Documentation Suggestions

### 11. `--weights` JSON format undocumented

Users training custom weights need to know which position maps to which
feature.

**Suggestion:** Add a table to SKILL.md:

| Position | Feature               |
|----------|-----------------------|
| 0        | sim_flat              |
| 1        | sim_yaml              |
| 2        | sim_nl                |
| 3        | sim_code              |
| 4        | yaml x nl interaction  |
| 5        | nl x code interaction  |
| 6        | yaml x code interaction  |
| 7        | sim_struct            |
| 8        | bias (intercept)      |

### 12. Flat channel's role is underspecified

SKILL.md says flat TF-IDF alone achieves F1=0.881, but doesn't explain
why multi-modal is needed.

> **Devil's advocate:** The explanation is already in the "Algorithm
> overview" section of SKILL.md. Inaccurate finding.

---

## Summary

| Category           | Count | Severity |
|--------------------|-------|----------|
| Correctness/Logic  | 2     | RED      |
| Performance        | 2     | YELLOW   |
| Robustness         | 3     | YELLOW   |
| Code Quality       | 3     | GREEN    |
| Documentation      | 2     | GREEN    |

**Top 3 recommendations (pre-devil's-advocate):**

1. Fix the Type-4 classification for absent-code pairs.
2. Refactor feature assembly into a shared utility.
3. Document the weights JSON layout in SKILL.md.

> **After devil's advocate:** Recommendation #1 is wrong (matches paper),
> #2 is over-engineering, and #3 has info already in source comments.
> The honest actionable core is closer to zero blocking issues.
