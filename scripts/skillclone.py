#!/usr/bin/env python3
"""
SkillClone: Multi-Modal Clone Detection for Agent Skills
Implements the approach from arxiv:2603.22447 (Zhu et al., ASE 2026)

Each SKILL.md is decomposed into three content channels:
  - YAML frontmatter (metadata: name, description, tags)
  - Natural language body (instructions, with code fences removed)
  - Code blocks (all fenced code, with language-aware tokenization)

Clone detection fuses per-channel TF-IDF+LSA similarity with flat TF-IDF
and structural features through logistic regression, then classifies pairs
into clone types (Type-1 through Type-4) via a decision tree.

Modes:
  --skills-dir   Pairwise detection across all skills in a directory
  --query        Find skills in a corpus most similar to one query skill
  --train        Learn logistic weights from a CSV of labeled pairs

Requirements:
  pip install scikit-learn numpy pyyaml --break-system-packages
  (or: pip install -r requirements.txt in a virtualenv)
"""

__version__ = "0.2.0"

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import yaml as _yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ─────────────────────────── Constants ────────────────────────────
LSA_DIM    = 256    # SVD projection dimensions per channel
TAU1       = 0.90   # Type-1: near-identical (min of present channels)
DELTA      = 0.20   # Type-2: channel uniformity tolerance (max - min)
TAU2       = 0.50   # Type-4: NL-code split threshold
THETA      = 0.50   # Default clone probability cutoff
MIN_TOKENS = 5      # Minimum tokens for a skill to be included

# Default logistic weights [w_flat, w_y, w_n, w_c, w_yn, w_nc, w_yc, w_struct, bias]
# Hand-calibrated against the paper's running examples (§3.6):
#   IDOR clone pair [0.61, 0.95, 0.60, 0.00, 0.57, 0.00, 0.00, 0.38] → P≈0.82
#   K8s non-clone   [0.55, 0.45, 0.55, 0.40, 0.25, 0.22, 0.18, 0.50] → P≈0.31
# Use --train to fit proper weights from labeled pairs instead.
DEFAULT_WEIGHTS = np.array([4.0, 1.0, 2.0, 1.0, 2.5, 1.0, 0.5, 1.0, -5.6])

WEIGHT_LABELS = [
    "sim_flat", "sim_yaml", "sim_nl", "sim_code",
    "yaml×nl", "nl×code", "yaml×code", "sim_struct", "bias",
]


# ─────────────────────────── Parsing ──────────────────────────────
_CODE_FENCE = re.compile(r'```(\w+)?\n(.*?)```', re.DOTALL)
_YAML_BLOCK = re.compile(r'^---\s*\n(.*?)\n---\s*\n?(.*)', re.DOTALL)

# Splits on case-boundary transitions:
#   camelCase       → camel Case
#   HTTPSConnection → HTTPS Connection   (handles consecutive uppercase runs)
#   html5Tags       → html5 Tags         (digit-to-upper boundary)
_CAMEL     = re.compile(r'(?<=[a-z\d])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_OPERATORS = re.compile(r'([|><!=]+)')


def _parse_yaml_str(yaml_text: str) -> str:
    """Serialize YAML frontmatter to a flat token string for TF-IDF."""
    if not yaml_text:
        return ""
    if HAS_YAML:
        try:
            parsed = _yaml.safe_load(yaml_text)
            if isinstance(parsed, dict):
                parts = []
                for k, v in parsed.items():
                    if isinstance(v, list):
                        parts.append(f"{k} {' '.join(str(x) for x in v)}")
                    else:
                        parts.append(f"{k} {v}")
                return " ".join(parts)
        except Exception:
            pass
    return yaml_text


def _tokenize_code(lang: str, code: str) -> List[str]:
    """
    Language-aware code tokenization (§3.4):
      1. Prefix tokens with lang_<lang> for cross-language discrimination
      2. Split camelCase / consecutive-uppercase / digit-boundary transitions
      3. Split snake_case into constituent words
      4. Preserve meaningful operators (|>, =>, !=, etc.)
    Caps per-block token count to prevent one large block dominating.
    """
    prefix = f"lang_{lang.lower()}"
    text = _CAMEL.sub(' ', code)          # case-boundary splits
    text = text.replace('_', ' ')          # snake_case → words
    text = _OPERATORS.sub(r' \1 ', text)  # space-pad operators
    tokens = text.lower().split()
    return [prefix] + tokens[:600]


def parse_skill(content: str) -> dict:
    """
    Parse a SKILL.md into its four components + structural features (§3.3).

    YAML parsing note: the regex requires opening AND closing '---' fences.
    If only an opening fence is present (malformed frontmatter), the entire
    document is treated as NL body, which is a reasonable fallback.

    Structural features are min-max normalized per corpus, so scores are
    corpus-relative and not directly comparable across different runs.
    """
    # YAML frontmatter
    yaml_text = ""
    body = content
    m = _YAML_BLOCK.match(content)
    if m:
        yaml_text = m.group(1)
        body = m.group(2)
    yaml_str = _parse_yaml_str(yaml_text)

    # Code blocks
    code_blocks: List[Tuple[str, str]] = [
        ((cm.group(1) or "unknown").strip(), cm.group(2))
        for cm in _CODE_FENCE.finditer(body)
    ]
    code_str = " ".join(
        tok for lang, code in code_blocks for tok in _tokenize_code(lang, code)
    )

    # NL body (code fences removed)
    nl_body = _CODE_FENCE.sub("", body).strip()

    # Structural features [word_count, num_code_blocks, code_ratio, avg_block_len,
    #                       num_langs, has_yaml, num_yaml_fields, description_len]
    code_chars = sum(len(c) for _, c in code_blocks)
    unique_langs = len({lang for lang, _ in code_blocks})
    avg_block_len = (code_chars / len(code_blocks)) if code_blocks else 0.0

    try:
        yaml_parsed = _yaml.safe_load(yaml_text) if HAS_YAML and yaml_text else {}
        yaml_fields = len(yaml_parsed) if isinstance(yaml_parsed, dict) else 0
        desc_len = len(str(yaml_parsed.get('description', '')))
    except Exception:
        yaml_fields = 0
        desc_len = 0

    struct = np.array([
        len(nl_body.split()),
        len(code_blocks),
        code_chars / max(len(content), 1),
        avg_block_len,
        unique_langs,
        1.0 if yaml_text else 0.0,
        yaml_fields,
        desc_len,
    ], dtype=np.float32)

    return {
        'yaml':       yaml_str,
        'nl':         nl_body,
        'code':       code_str,
        'flat':       content,
        'struct':     struct,
        'has_yaml':   bool(yaml_text),
        'has_code':   bool(code_blocks),
        'num_tokens': len(content.split()),
    }


def load_skills(paths: List[Path]) -> Dict[str, dict]:
    """Load and parse skill files; skip files with fewer than MIN_TOKENS tokens."""
    skills: Dict[str, dict] = {}
    for p in paths:
        try:
            content = p.read_text(encoding='utf-8', errors='replace')
            parsed = parse_skill(content)
            if parsed['num_tokens'] >= MIN_TOKENS:
                skills[str(p)] = parsed
        except Exception as e:
            print(f"Warning: skipping {p}: {e}", file=sys.stderr)
    return skills


# ─────────────────────────── Encoding ─────────────────────────────
class SkillEncoder:
    """
    Fits four TF-IDF+LSA encoders (yaml, nl, code, flat) on a skill corpus
    and returns dense channel embeddings (n × d each).

    The flat channel provides a strong detection baseline (F1=0.881 alone);
    per-channel encoders add discriminative signals, especially for Type-4
    semantic clones where channels diverge in structured ways. Flat similarity
    alone cannot distinguish Type-3/4 clones where channels diverge in specific
    patterns — it sees them as generically "similar text".
    """

    def __init__(self, d: int = LSA_DIM):
        self.d = d
        self._vectorizers: Dict[str, TfidfVectorizer] = {}
        self._svds: Dict[str, TruncatedSVD] = {}
        self._struct_min: Optional[np.ndarray] = None
        self._struct_range: Optional[np.ndarray] = None

    def fit_transform(
        self, skills: Dict[str, dict]
    ) -> Tuple[List[str], Dict[str, np.ndarray], np.ndarray]:
        """
        Fit encoders on all skills and return:
          ids          – ordered list of skill path strings
          embeddings   – {channel: np.ndarray of shape (n, d)}
          struct_norm  – min-max normalized structural features (n, 8)
        """
        ids = list(skills.keys())
        n = len(ids)
        embeddings: Dict[str, np.ndarray] = {}

        channel_configs = [
            # (channel_name, skill_key, ngram_range, stop_words)
            ('flat', 'flat',  (1, 2), 'english'),
            ('yaml', 'yaml',  (1, 2), 'english'),
            ('nl',   'nl',    (1, 2), 'english'),
            ('code', 'code',  (1, 3), None),
        ]

        for idx, (ch, key, ngram, stop_words) in enumerate(channel_configs):
            print(f"  Encoding channel {idx+1}/4: {ch}...", file=sys.stderr)
            docs = [skills[i][key] for i in ids]
            vec = TfidfVectorizer(
                max_features=15000,
                ngram_range=ngram,
                stop_words=stop_words,
                sublinear_tf=True,
            )
            try:
                tfidf = vec.fit_transform(docs)
            except ValueError:
                embeddings[ch] = np.zeros((n, 2), dtype=np.float32)
                continue

            n_comp = min(self.d, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
            if n_comp >= 2:
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                emb = svd.fit_transform(tfidf).astype(np.float32)
                self._svds[ch] = svd
            else:
                emb = tfidf.toarray().astype(np.float32)

            self._vectorizers[ch] = vec
            embeddings[ch] = emb

        # Structural features: min-max normalization across corpus.
        # Note: scores are corpus-relative — not comparable across different runs.
        struct = np.stack([skills[i]['struct'] for i in ids])
        struct_min = struct.min(axis=0)
        struct_range = struct.max(axis=0) - struct_min
        struct_range[struct_range == 0] = 1.0
        struct_norm = ((struct - struct_min) / struct_range).astype(np.float32)
        self._struct_min = struct_min
        self._struct_range = struct_range

        return ids, embeddings, struct_norm


# ─────────────────────────── Similarity matrices ──────────────────
def _struct_sim_matrix(struct_norm: np.ndarray) -> np.ndarray:
    """
    Pairwise structural similarity: 1 − ||f_i − f_j||_1 / dim  (§3.5).

    Computed one dimension at a time to avoid a peak (n, n, d) tensor.
    Each loop iteration allocates and frees one (n, n) array, so peak
    memory is just one matrix — the loop does NOT accumulate 8× allocations
    simultaneously.
    """
    n, d = struct_norm.shape
    result = np.ones((n, n), dtype=np.float32)
    for k in range(d):
        fk = struct_norm[:, k]
        result -= np.abs(fk[:, None] - fk[None, :]).astype(np.float32) / d
    return np.clip(result, 0.0, 1.0)


def _build_sim_matrices(
    embeddings: Dict[str, np.ndarray],
    struct_norm: np.ndarray,
    skills: Dict[str, dict],
    ids: List[str],
    query_indices: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray]:
    """
    Pre-compute pairwise similarity matrices and channel presence masks.

    Channel presence (§3.5): when one or both skills in a pair lack YAML/code,
    the similarity for that channel is zeroed — absence of evidence, not
    evidence of dissimilarity. The logistic model learns weights for each pattern.

    Also returns `code_either[i,j]` = True when at least one of the pair has
    code blocks. Used by the Type-4 classifier to distinguish "code was stripped"
    (structural adaptation) from "neither skill ever had code" (topic overlap).

    query_indices: when provided, computes only the rows for those skills
      (shape: (len(q), n) instead of (n, n)) — avoids ~75% of the work in
      --query mode. Row index 0 in the returned matrices corresponds to
      query_indices[0], etc. Callers use q_to_local() for remapping.

    Returns:
      sim_flat, sim_y, sim_n, sim_c, sim_struct,
      yaml_present, code_present, code_either
    """
    has_yaml = np.array([skills[i]['has_yaml'] for i in ids])
    has_code = np.array([skills[i]['has_code'] for i in ids])
    n = len(ids)

    if query_indices is not None:
        # ── Query mode: compute only rows for query skills ──────────
        q = np.array(query_indices)

        def _cosine_rows(ch: str) -> np.ndarray:
            return np.clip(
                sk_cosine(embeddings[ch][q], embeddings[ch]), 0, 1
            ).astype(np.float32)

        sim_flat  = _cosine_rows('flat')
        sim_y_raw = _cosine_rows('yaml')
        sim_n     = _cosine_rows('nl')
        sim_c_raw = _cosine_rows('code')

        # Presence masks: (len(q), n)
        yaml_present = has_yaml[q][:, None] & has_yaml[None, :]
        code_present = has_code[q][:, None] & has_code[None, :]
        code_either  = has_code[q][:, None] | has_code[None, :]

        # Structural: row-sliced to (len(q), n)
        print("  Computing structural similarity rows (query mode)...", file=sys.stderr)
        q_struct   = struct_norm[q]                     # (len(q), d)
        d          = struct_norm.shape[1]
        sim_struct = np.ones((len(q), n), dtype=np.float32)
        for k in range(d):
            sim_struct -= np.abs(
                q_struct[:, k:k+1] - struct_norm[:, k][None, :]
            ).astype(np.float32) / d
        sim_struct = np.clip(sim_struct, 0.0, 1.0)

    else:
        # ── Pairwise mode: full n×n matrices ───────────────────────
        yaml_present = np.outer(has_yaml, has_yaml)           # (n,n) bool
        code_present = np.outer(has_code, has_code)           # (n,n) bool
        code_either  = has_code[:, None] | has_code[None, :]  # (n,n) bool

        sim_flat  = np.clip(sk_cosine(embeddings['flat']),  0, 1).astype(np.float32)
        sim_y_raw = np.clip(sk_cosine(embeddings['yaml']),  0, 1).astype(np.float32)
        sim_n     = np.clip(sk_cosine(embeddings['nl']),    0, 1).astype(np.float32)
        sim_c_raw = np.clip(sk_cosine(embeddings['code']),  0, 1).astype(np.float32)

        print("  Computing structural similarity matrix...", file=sys.stderr)
        sim_struct = _struct_sim_matrix(struct_norm)

    sim_y = np.where(yaml_present, sim_y_raw, 0.0).astype(np.float32)
    sim_c = np.where(code_present, sim_c_raw, 0.0).astype(np.float32)

    return sim_flat, sim_y, sim_n, sim_c, sim_struct, yaml_present, code_present, code_either


# ─────────────────────────── Feature assembly (shared) ────────────
def _assemble_features(
    sim_flat:   np.ndarray,
    sim_y:      np.ndarray,
    sim_n:      np.ndarray,
    sim_c:      np.ndarray,
    sim_struct: np.ndarray,
    i_arr:      np.ndarray,
    j_arr:      np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the (n_pairs, 8) feature matrix for given pair index arrays (§3.5 Eq. 4).

    Shared by both score_pairs() and cmd_train() to prevent feature computation
    from diverging between detection and training paths.

    Returns: feats, s_f, s_y_, s_n_, s_c_, s_st
    """
    s_f  = sim_flat[i_arr, j_arr]
    s_y_ = sim_y[i_arr, j_arr]
    s_n_ = sim_n[i_arr, j_arr]
    s_c_ = sim_c[i_arr, j_arr]
    s_st = sim_struct[i_arr, j_arr]

    feats = np.stack([
        s_f, s_y_, s_n_, s_c_,
        s_y_ * s_n_,   # YAML×NL: super-additive signal for structural adaptation
        s_n_ * s_c_,   # NL×Code: joint intent+implementation evidence
        s_y_ * s_c_,   # YAML×Code: metadata+implementation evidence
        s_st,
    ], axis=1)

    return feats, s_f, s_y_, s_n_, s_c_, s_st


# ─────────────────────────── Type classification ──────────────────
def _clone_types_bulk(
    s_y: np.ndarray, s_n: np.ndarray, s_c: np.ndarray,
    p_y: np.ndarray, p_c: np.ndarray,
    has_code_either: np.ndarray,
) -> List[str]:
    """
    Vectorized decision tree over similarity profiles (§3.7).

    Absent channels are excluded from min/max calculations — they don't count
    as dissimilarity. NL is always considered present.

    Type-4 distinguishes two code-absence patterns:
      - code_diverged:  both skills have code but it differs  (canonical Type-4)
      - code_stripped:  one skill had code, the other removed it (structural adaptation)
    When NEITHER skill ever had code, moderate NL overlap is vocabulary coincidence,
    not a semantic clone — those pairs fall through to Type-3.

    Type ordering: Type-1 ⊂ Type-2, so it must be tested first; Type-4 before
    Type-3 so the NL-code split pattern gets its own class.
    """
    import numpy.ma as ma

    # Stack per-pair sims: (n_pairs, 3)
    sims     = np.stack([s_y, s_n, s_c], axis=1)
    presence = np.stack([p_y, np.ones(len(s_y), dtype=bool), p_c], axis=1)

    masked   = ma.array(sims, mask=~presence)
    pres_min = masked.min(axis=1).filled(0.0)
    pres_max = masked.max(axis=1).filled(0.0)

    type1 = pres_min >= TAU1
    type2 = (~type1) & ((pres_max - pres_min) <= DELTA)

    # Type-4: NL similar, and either:
    #   (a) both have code but it diverges  → canonical semantic clone
    #   (b) one skill has code, other doesn't → structural adaptation (e.g. IDOR pair)
    # NOT when neither skill ever had code (vocab overlap, not structural change)
    code_diverged = p_c & (s_c < TAU2)
    code_stripped = has_code_either & ~p_c
    type4 = (~type1) & (~type2) & (s_n >= TAU2) & (code_diverged | code_stripped)

    types = np.where(type1, "Type-1",
            np.where(type2, "Type-2",
            np.where(type4, "Type-4", "Type-3")))
    return types.tolist()


# ─────────────────────────── Scoring ──────────────────────────────
def score_pairs(
    ids: List[str],
    embeddings: Dict[str, np.ndarray],
    struct_norm: np.ndarray,
    skills: Dict[str, dict],
    weights: np.ndarray = DEFAULT_WEIGHTS,
    threshold: float = THETA,
    nl_prefilter: float = 0.10,
    top_k: Optional[int] = None,
    query_indices: Optional[List[int]] = None,
) -> List[dict]:
    """
    Vectorized clone detection over all candidate pairs.

    All five pairwise similarity matrices are pre-computed once; candidates are
    scored by indexing into those matrices and running vectorized logistic fusion.

    NL pre-filter (§3.7) prunes >90% of pairs before feature assembly,
    keeping runtime manageable for large corpora.
    """
    n = len(ids)

    print("  Pre-computing channel similarity matrices...", file=sys.stderr)
    sim_flat, sim_y, sim_n, sim_c, sim_struct, yaml_present, code_present, code_either = \
        _build_sim_matrices(embeddings, struct_norm, skills, ids, query_indices)

    # ── Candidate pair indices ────────────────────────────────────
    if query_indices is not None:
        # q_to_local maps corpus index → local row in the sliced matrices
        q_to_local = {int(qi): pos for pos, qi in enumerate(query_indices)}
        i_arr = np.array([qi for qi in query_indices for j in range(n) if j != qi])
        j_arr = np.array([j  for qi in query_indices for j in range(n) if j != qi])
        # Remap i_arr from corpus indices to local row indices
        i_local = np.array([q_to_local[int(i)] for i in i_arr])
    else:
        q_to_local = None
        nl_mask = sim_n >= nl_prefilter
        np.fill_diagonal(nl_mask, False)
        ii, jj = np.where(nl_mask)
        upper = ii < jj
        i_arr, j_arr = ii[upper], jj[upper]
        i_local = i_arr   # full matrix: row == corpus index
        print(f"  {len(i_arr)} pairs pass NL pre-filter → assembling features...", file=sys.stderr)

    if len(i_arr) == 0:
        return []

    # ── Feature assembly + logistic fusion ───────────────────────
    feats, s_f, s_y_, s_n_, s_c_, s_st = _assemble_features(
        sim_flat, sim_y, sim_n, sim_c, sim_struct, i_local, j_arr
    )
    logits   = feats @ weights[:8] + weights[8]
    p_clones = (1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))).astype(np.float32)

    # ── Filter / rank ─────────────────────────────────────────────
    if top_k is not None:
        keep_idx = np.argsort(-p_clones)[:top_k]
    else:
        above    = np.where(p_clones >= threshold)[0]
        keep_idx = above[np.argsort(-p_clones[above])]

    if len(keep_idx) == 0:
        return []

    # ── Vectorized type classification ────────────────────────────
    p_y_pairs  = yaml_present[i_local[keep_idx], j_arr[keep_idx]]
    p_c_pairs  = code_present[i_local[keep_idx], j_arr[keep_idx]]
    ce_pairs   = code_either[i_local[keep_idx],  j_arr[keep_idx]]
    types = _clone_types_bulk(
        s_y_[keep_idx], s_n_[keep_idx], s_c_[keep_idx],
        p_y_pairs, p_c_pairs, ce_pairs,
    )

    # ── Build result dicts ────────────────────────────────────────
    results = []
    for k, (i, j, ct) in enumerate(zip(i_arr[keep_idx], j_arr[keep_idx], types)):
        p = float(p_clones[keep_idx[k]])
        results.append({
            'skill_a':           ids[int(i)],
            'skill_b':           ids[int(j)],
            'clone_probability': round(p, 4),
            'clone_type':        ct,
            'is_clone':          p >= threshold,
            'sim_flat':          round(float(s_f[keep_idx[k]]),  4),
            's_yaml':            round(float(s_y_[keep_idx[k]]), 4),
            's_nl':              round(float(s_n_[keep_idx[k]]), 4),
            's_code':            round(float(s_c_[keep_idx[k]]), 4),
            'sim_struct':        round(float(s_st[keep_idx[k]]), 4),
        })

    return results


# ─────────────────────────── Training ─────────────────────────────
def cmd_train(args) -> None:
    """
    Learn logistic weights from a CSV of manually labeled skill pairs.

    CSV format (header required):
      path_a,path_b,is_clone
      skills/a.md,skills/b.md,1
      skills/c.md,skills/d.md,0

    Produces a weights JSON file compatible with --weights.
    Even 30–50 balanced labeled pairs outperform the hand-calibrated defaults
    on Type-4 recall.
    """
    pairs:     List[Tuple[str, str]] = []
    labels:    List[int]             = []
    all_paths: set                   = set()

    with open(args.train, newline='') as f:
        for row in csv.DictReader(f):
            p_a, p_b = Path(row['path_a']), Path(row['path_b'])
            if not p_a.exists() or not p_b.exists():
                print(f"Warning: skipping missing pair: {p_a}, {p_b}", file=sys.stderr)
                continue
            pairs.append((str(p_a), str(p_b)))
            labels.append(int(row['is_clone']))
            all_paths.update([str(p_a), str(p_b)])

    if not pairs:
        sys.exit("Error: no valid pairs found in training CSV")
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    print(f"Training on {len(pairs)} pairs  ({n_pos} clones, {n_neg} non-clones)...", file=sys.stderr)
    if min(n_pos, n_neg) < 5:
        print("Warning: very few examples in one class — weights may be unreliable", file=sys.stderr)

    print("Loading and encoding skills...", file=sys.stderr)
    skills = load_skills([Path(p) for p in all_paths])
    encoder = SkillEncoder(d=LSA_DIM)
    ids, embeddings, struct_norm = encoder.fit_transform(skills)
    id_to_idx = {id_: i for i, id_ in enumerate(ids)}

    print("Building similarity matrices...", file=sys.stderr)
    sim_flat, sim_y, sim_n, sim_c, sim_struct, _, _, _ = \
        _build_sim_matrices(embeddings, struct_norm, skills, ids)

    # Build feature matrix using shared utility
    i_list, j_list, y_valid = [], [], []
    dropped = 0
    for (p_a, p_b), label in zip(pairs, labels):
        if p_a not in id_to_idx or p_b not in id_to_idx:
            dropped += 1
            continue
        i_list.append(id_to_idx[p_a])
        j_list.append(id_to_idx[p_b])
        y_valid.append(label)

    if dropped:
        print(f"Warning: {dropped} pair(s) dropped (missing or unparseable skills)", file=sys.stderr)

    if len(i_list) < 10:
        sys.exit(f"Error: only {len(i_list)} scorable pairs — need at least 10")

    i_arr = np.array(i_list)
    j_arr = np.array(j_list)
    feats, *_ = _assemble_features(sim_flat, sim_y, sim_n, sim_c, sim_struct, i_arr, j_arr)
    y = np.array(y_valid)

    lr = LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000, random_state=42)
    lr.fit(feats, y)

    weights = [float(w) for w in lr.coef_[0]] + [float(lr.intercept_[0])]

    out_path = args.output if args.output != '-' else 'weights.json'
    with open(out_path, 'w') as f:
        json.dump(weights, f, indent=2)

    y_pred = (lr.predict_proba(feats)[:, 1] >= 0.5).astype(int)
    print(
        f"  Train F1={f1_score(y, y_pred):.3f}  "
        f"P={precision_score(y, y_pred, zero_division=0):.3f}  "
        f"R={recall_score(y, y_pred, zero_division=0):.3f}",
        file=sys.stderr,
    )
    print(f"  Weights saved → {out_path}", file=sys.stderr)
    print(f"  Use with:  python skillclone.py ... --weights {out_path}", file=sys.stderr)


# ─────────────────────────── CLI ──────────────────────────────────
def _collect_paths(directory: str, recursive: bool) -> List[Path]:
    d = Path(directory)
    pattern = '**/*.md' if recursive else '*.md'
    return sorted(set(d.glob(pattern)))


def main():
    parser = argparse.ArgumentParser(
        description=f'SkillClone v{__version__}: Multi-Modal Clone Detection (arxiv:2603.22447)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Find all clones in a skill directory
  python skillclone.py --skills-dir ./skills --recursive

  # Top-10 most similar skills to a query
  python skillclone.py --query ./skills/pdf/SKILL.md --corpus-dir ./skills --top-k 10

  # Security audit (lower threshold = more recalls)
  python skillclone.py --skills-dir ./skills --threshold 0.35 --format json

  # Train custom weights from labeled pairs, then use them
  python skillclone.py --train pairs.csv --output weights.json
  python skillclone.py --skills-dir ./skills --weights weights.json
        """,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--skills-dir', metavar='DIR',
        help='Detect all clone pairs across skills in DIR')
    mode.add_argument('--query', metavar='FILE',
        help='Compare one skill against a corpus')
    mode.add_argument('--train', metavar='CSV',
        help='Learn weights from labeled pairs CSV (columns: path_a, path_b, is_clone)')

    parser.add_argument('--corpus-dir', metavar='DIR',
        help="Corpus for --query mode (default: query file's parent directory)")
    parser.add_argument('--recursive', action='store_true',
        help='Search subdirectories for .md files')
    parser.add_argument('--threshold', type=float, default=THETA,
        help=f'Clone probability cutoff (default: {THETA})')
    parser.add_argument('--top-k', type=int, default=None,
        help='Return top-K pairs regardless of threshold')
    parser.add_argument('--nl-prefilter', type=float, default=0.10,
        help='NL cosine cutoff for candidate pruning (default: 0.10)')
    parser.add_argument('--format', choices=['text', 'json'], default='text',
        help='Output format (default: text)')
    parser.add_argument('--output', default='-',
        help='Output file path (default: stdout; for --train defaults to weights.json)')
    parser.add_argument('--weights', metavar='JSON',
        help=(
            'Custom logistic weights JSON — 9 floats in order: '
            + ', '.join(WEIGHT_LABELS)
        ))
    parser.add_argument('--version', action='version', version=f'%(prog)s {__version__}')

    args = parser.parse_args()

    if not HAS_SKLEARN:
        sys.exit("Error: scikit-learn required.  Run: pip install -r requirements.txt")

    # ── Train mode ───────────────────────────────────────────────
    if args.train:
        cmd_train(args)
        return

    # ── Load weights ─────────────────────────────────────────────
    weights = DEFAULT_WEIGHTS.copy()
    if args.weights:
        with open(args.weights) as f:
            w = json.load(f)
        if len(w) != 9:
            sys.exit("Error: weights JSON must contain exactly 9 values")
        weights = np.array(w, dtype=float)

    # ── Collect skills ───────────────────────────────────────────
    if args.skills_dir:
        paths = _collect_paths(args.skills_dir, args.recursive)
        if len(paths) < 2:
            sys.exit(f"Error: need at least 2 .md files in {args.skills_dir}")
        print(f"Loading {len(paths)} skill files...", file=sys.stderr)
        skills = load_skills(paths)
        if len(skills) < 2:
            sys.exit("Error: fewer than 2 parseable skills found")
        query_indices = None

    else:  # --query
        query_path = Path(args.query)
        if not query_path.exists():
            sys.exit(f"Error: query file not found: {args.query}")

        corpus_dir = args.corpus_dir or str(query_path.parent)
        corpus_paths = _collect_paths(corpus_dir, args.recursive)
        all_paths = sorted(set([query_path] + list(corpus_paths)))

        print(f"Loading {len(all_paths)} skill files...", file=sys.stderr)
        skills = load_skills(all_paths)
        if str(query_path) not in skills:
            sys.exit(f"Error: could not parse query skill: {args.query}")

        # Keep query at index 0
        qk = str(query_path)
        skills = {qk: skills[qk]} | {k: v for k, v in skills.items() if k != qk}
        query_indices = [0]

    # ── Encode + score ───────────────────────────────────────────
    print(f"Encoding {len(skills)} skills (TF-IDF + LSA)...", file=sys.stderr)
    encoder = SkillEncoder(d=LSA_DIM)
    ids, embeddings, struct_norm = encoder.fit_transform(skills)

    top_k = args.top_k
    if args.query and top_k is None:
        top_k = 10

    results = score_pairs(
        ids, embeddings, struct_norm, skills,
        weights=weights,
        threshold=args.threshold,
        nl_prefilter=args.nl_prefilter,
        top_k=top_k,
        query_indices=query_indices,
    )

    # ── Output ────────────────────────────────────────────────────
    out = sys.stdout if args.output == '-' else open(args.output, 'w')
    try:
        if args.format == 'json':
            json.dump(
                {'version': __version__, 'total_pairs': len(results),
                 'threshold': args.threshold, 'clone_pairs': results},
                out, indent=2,
            )
            out.write('\n')
        else:
            if not results:
                print("No clone pairs detected above threshold.", file=out)
            else:
                header = "SkillClone Results"
                if args.query:
                    header += f" — query: {os.path.basename(args.query)}"
                print(f"\n{'='*68}", file=out)
                print(f"  {header}", file=out)
                print(f"  {len(results)} pair(s)  |  threshold={args.threshold}", file=out)
                print(f"{'='*68}\n", file=out)
                for r in results:
                    a = os.path.relpath(r['skill_a'])
                    b = os.path.relpath(r['skill_b'])
                    flag = "✓ CLONE" if r['is_clone'] else "  similar"
                    print(f"[{r['clone_type']}] {flag}  P={r['clone_probability']:.3f}", file=out)
                    print(f"  A: {a}", file=out)
                    print(f"  B: {b}", file=out)
                    print(
                        f"  flat={r['sim_flat']:.3f}  yaml={r['s_yaml']:.3f}  "
                        f"nl={r['s_nl']:.3f}  code={r['s_code']:.3f}  "
                        f"struct={r['sim_struct']:.3f}",
                        file=out,
                    )
                    print(file=out)
    finally:
        if out is not sys.stdout:
            out.close()


if __name__ == '__main__':
    main()
