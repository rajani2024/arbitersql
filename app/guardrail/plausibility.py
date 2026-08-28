"""
Plausibility detector: the hallucination safety net. It checks a parsed
query's tables and columns against the real schema and classifies each
unknown name as a near-miss (resembles a real name; likely a generation
slip, eligible for one bounded retry) or foreign (no resemblance; hard
block). It also flags joins between real tables that have no
foreign-key path connecting them.

Name similarity is hybrid: the higher of a character-similarity ratio
and a semantic embedding similarity, compared against candidates that
include not only each real name but also its underscore-split
components (so "employe" matches the "employees" component of
"bank_employees" rather than the diluted whole-string embedding). The
embedding model is loaded lazily and only when there is an unknown name
to classify, so a fully valid query never touches it.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
# Force the embedding model offline: given only a model name,
# SentenceTransformer pings the Hugging Face Hub to check for updates
# even when the model is already cached locally, so a transient network
# failure would break this guardrail. These env vars make huggingface_hub
# use the local cache only. setdefault() lets any deployment-level
# setting take precedence, matching the two env vars above.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from schema_catalog import SCHEMA_CATALOG, TABLE_RELATIONSHIPS
from query_parser import parse_query

NEAR_MISS_SIMILARITY_THRESHOLD = 0.75
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_KNOWN_TABLES = {entry["table"] for entry in SCHEMA_CATALOG}
_COLUMNS_BY_TABLE = {
    entry["table"]: {col["name"] for col in entry["columns"]}
    for entry in SCHEMA_CATALOG
}
_ALL_KNOWN_COLUMNS = set()
for _cols in _COLUMNS_BY_TABLE.values():
    _ALL_KNOWN_COLUMNS |= _cols

_model = None
_table_candidate_map = None
_table_candidate_names = None
_table_candidate_embeddings = None
_column_candidate_map = None
_column_candidate_names = None
_column_candidate_embeddings = None


def _expand_names_for_matching(names: set[str]) -> dict[str, str]:
    """Expand a set of real names into a candidate map that also contains
    each name's underscore-split components.

    Parameters
    ----------
    names : set[str] (required)
        The real table or column names.

    Returns
    -------
    dict[str, str]
        Maps each candidate string (whole name or component) to the real
        name it represents. A component already mapped is not
        overwritten.

    Example
    -------
    >>> _expand_names_for_matching({"bank_employees"})
    {'bank_employees': 'bank_employees', 'bank': 'bank_employees', 'employees': 'bank_employees'}
    """
    candidate_to_real = {}
    for name in names:
        candidate_to_real[name] = name
        for part in name.split("_"):
            if part and part not in candidate_to_real:
                candidate_to_real[part] = name
    return candidate_to_real


def _get_embedding_model():
    """Return the shared SentenceTransformer model, importing and loading
    it on first use.

    Returns
    -------
    SentenceTransformer
        The loaded ``all-MiniLM-L6-v2`` model.

    Example
    -------
    >>> _get_embedding_model().encode(["employees"]).shape
    (1, 384)
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _get_table_candidates():
    """Return the cached table-name matching candidates, building them
    (expanded names, sorted list, embeddings) on first use.

    Returns
    -------
    tuple
        ``(candidate_map, candidate_names, candidate_embeddings)`` for
        table names, where ``candidate_map`` maps candidate string to
        real table name.

    Example
    -------
    >>> cmap, names, embs = _get_table_candidates()
    >>> cmap["employees"]
    'bank_employees'
    """
    global _table_candidate_map, _table_candidate_names, _table_candidate_embeddings
    if _table_candidate_embeddings is None:
        _table_candidate_map = _expand_names_for_matching(_KNOWN_TABLES)
        _table_candidate_names = sorted(_table_candidate_map.keys())
        model = _get_embedding_model()
        _table_candidate_embeddings = model.encode(_table_candidate_names)
    return _table_candidate_map, _table_candidate_names, _table_candidate_embeddings


def _get_column_candidates():
    """Return the cached column-name matching candidates, building them
    (expanded names, sorted list, embeddings) on first use.

    Returns
    -------
    tuple
        ``(candidate_map, candidate_names, candidate_embeddings)`` for
        column names, where ``candidate_map`` maps candidate string to
        real column name.

    Example
    -------
    >>> cmap, names, embs = _get_column_candidates()
    >>> "fico_range_low" in cmap
    True
    """
    global _column_candidate_map, _column_candidate_names, _column_candidate_embeddings
    if _column_candidate_embeddings is None:
        _column_candidate_map = _expand_names_for_matching(_ALL_KNOWN_COLUMNS)
        _column_candidate_names = sorted(_column_candidate_map.keys())
        model = _get_embedding_model()
        _column_candidate_embeddings = model.encode(_column_candidate_names)
    return _column_candidate_map, _column_candidate_names, _column_candidate_embeddings


def _cosine_sims(vector, matrix):
    """Compute cosine similarity between one vector and each row of a
    matrix.

    Parameters
    ----------
    vector : array-like (required)
        The query embedding.
    matrix : array-like (required)
        A 2-D array of candidate embeddings, one per row.

    Returns
    -------
    numpy.ndarray
        A 1-D array of similarities, one per row of ``matrix``.

    Example
    -------
    >>> _cosine_sims([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
    array([1., 0.])
    """
    import numpy as np
    vector = np.array(vector)
    matrix = np.array(matrix)
    dot = matrix @ vector
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    return dot / (norms + 1e-8)


def _character_similarity(name: str, candidate_names: list[str]) -> tuple[float, str]:
    """Find the candidate most similar to ``name`` by character-level
    sequence ratio.

    Parameters
    ----------
    name : str (required)
        The unknown name to match.
    candidate_names : list[str] (required)
        The candidate strings to compare against.

    Returns
    -------
    tuple[float, str]
        ``(best_ratio, best_candidate)``; ``(0.0, "")`` when there are no
        candidates.

    Example
    -------
    >>> _character_similarity("loan", ["loans", "customers"])
    (0.888..., 'loans')
    """
    if not candidate_names:
        return 0.0, ""
    scores = [(SequenceMatcher(None, name, c).ratio(), c) for c in candidate_names]
    return max(scores, key=lambda x: x[0])


def _semantic_similarity(name: str, candidate_names: list[str], candidate_embeddings) -> tuple[float, str]:
    """Find the candidate most similar to ``name`` by embedding cosine
    similarity.

    Parameters
    ----------
    name : str (required)
        The unknown name to match.
    candidate_names : list[str] (required)
        The candidate strings, aligned with ``candidate_embeddings``.
    candidate_embeddings : array-like (required)
        Precomputed embeddings for ``candidate_names``.

    Returns
    -------
    tuple[float, str]
        ``(best_similarity, best_candidate)``; ``(0.0, "")`` when there
        are no candidates.

    Example
    -------
    >>> _semantic_similarity("staff", names, embeddings)
    (0.71, 'employees')
    """
    if not candidate_names:
        return 0.0, ""
    model = _get_embedding_model()
    name_embedding = model.encode([name])[0]
    sims = _cosine_sims(name_embedding, candidate_embeddings)
    best_idx = int(sims.argmax())
    return float(sims[best_idx]), candidate_names[best_idx]


def _hybrid_similarity(name: str, candidate_map: dict, candidate_names: list[str], candidate_embeddings) -> dict:
    """Score an unknown name against the candidates using the better of
    character and semantic similarity.

    Parameters
    ----------
    name : str (required)
        The unknown table or column name.
    candidate_map : dict (required)
        Maps candidate string to the real name it stands for.
    candidate_names : list[str] (required)
        The candidate strings, aligned with ``candidate_embeddings``.
    candidate_embeddings : array-like (required)
        Precomputed embeddings for ``candidate_names``.

    Returns
    -------
    dict
        ``{"similarity": float, "char_similarity": float,
        "semantic_similarity": float, "method": "character"|"semantic",
        "matched_against": str, "matched_real_name": str | None}``.
        ``similarity`` is clamped to at most 1.0.

    Example
    -------
    >>> _hybrid_similarity("employe", cmap, names, embs)
    {'similarity': 0.93, 'method': 'character', 'matched_against': 'employees', 'matched_real_name': 'bank_employees', ...}
    """
    char_score, char_best = _character_similarity(name, candidate_names)
    semantic_score, semantic_best = _semantic_similarity(name, candidate_names, candidate_embeddings)

    if char_score >= semantic_score:
        combined, method, matched_candidate = char_score, "character", char_best
    else:
        combined, method, matched_candidate = semantic_score, "semantic", semantic_best

    # Clamp to 1.0: cosine similarity against a near-identical vector can
    # overshoot the mathematical bound by a floating-point epsilon, which
    # would otherwise round implausibility_score to -0.0 downstream.
    combined = min(combined, 1.0)

    return {
        "similarity": combined,
        "char_similarity": round(char_score, 3),
        "semantic_similarity": round(semantic_score, 3),
        "method": method,
        "matched_against": matched_candidate,
        "matched_real_name": candidate_map.get(matched_candidate),
    }


def _find_disconnected_groups(referenced_tables: list[str]) -> list[tuple]:
    """Detect whether the referenced tables split into more than one
    connected component under the foreign-key graph.

    Parameters
    ----------
    referenced_tables : list[str] (required)
        The real tables a query joins.

    Returns
    -------
    list[tuple]
        One ``(table_a, table_b)`` representative pair per adjacent pair
        of disconnected components; empty when the tables are all
        connected or fewer than two were given.

    Example
    -------
    >>> _find_disconnected_groups(["bank_employees", "customers"])
    [('bank_employees', 'customers')]
    """
    if len(referenced_tables) < 2:
        return []

    unvisited = set(referenced_tables)
    components = []
    while unvisited:
        start = next(iter(unvisited))
        component = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            neighbors = set(TABLE_RELATIONSHIPS.get(current, [])) & unvisited
            for n in neighbors:
                if n not in component:
                    component.add(n)
                    frontier.append(n)
        components.append(component)
        unvisited -= component

    if len(components) <= 1:
        return []

    disconnected_pairs = []
    for i in range(len(components) - 1):
        a = next(iter(components[i]))
        b = next(iter(components[i + 1]))
        disconnected_pairs.append((a, b))
    return disconnected_pairs


def compute_plausibility(parsed: dict) -> dict:
    """Check a parsed query for hallucinated tables/columns and
    unsupported joins, and return an allow/flag/block verdict.

    Parameters
    ----------
    parsed : dict (required)
        A ``parse_query`` result. Malformed or missing input returns an
        ``"allow"`` verdict with empty diagnostics.

    Returns
    -------
    dict
        ``{"action": "block"|"flag"|"allow", "reasons": list[str],
        "implausibility_score": float, "diagnostics": dict}``. ``block``
        with score 1.0 when any name is foreign; ``flag`` for near-miss
        names (score ``1 - avg_similarity``) or unsupported joins (score
        ``0.3`` per disconnected pair, capped at 1.0); otherwise
        ``allow`` with score 0.0.

    Example
    -------
    >>> compute_plausibility(parse_query("SELECT * FROM loan WHERE grade = 'A'"))
    {'action': 'flag', 'reasons': ['References table(s) resembling real tables...'], 'implausibility_score': 0.11, 'diagnostics': {...}}
    """
    # Malformed or missing input is treated as "nothing to evaluate"
    # rather than flagged or blocked.
    if not parsed or not isinstance(parsed, dict):
        return {
            "action": "allow",
            "reasons": [],
            "implausibility_score": 0.0,
            "diagnostics": {
                "unknown_tables": [], "unknown_columns": [], "implausible_joins": [],
                "foreign_tables": [], "foreign_columns": [],
                "near_miss_tables": [], "near_miss_columns": [],
                "table_similarity_details": {}, "column_similarity_details": {},
            },
        }

    tables = parsed.get("tables") or []
    columns = parsed.get("columns") or []

    unknown_tables = [t for t in tables if t not in _KNOWN_TABLES]
    known_referenced_tables = [t for t in tables if t in _KNOWN_TABLES]
    known_columns_in_scope = set()
    for t in known_referenced_tables:
        known_columns_in_scope |= _COLUMNS_BY_TABLE[t]

    unknown_columns = []
    if columns != ["*"]:
        unknown_columns = [c for c in columns if c not in known_columns_in_scope]

    implausible_joins = _find_disconnected_groups(known_referenced_tables)

    table_similarity_details = {}
    column_similarity_details = {}
    if unknown_tables:
        table_map, table_names, table_embeddings = _get_table_candidates()
        for t in unknown_tables:
            table_similarity_details[t] = _hybrid_similarity(t, table_map, table_names, table_embeddings)
    if unknown_columns:
        column_map, column_names, column_embeddings = _get_column_candidates()
        for c in unknown_columns:
            column_similarity_details[c] = _hybrid_similarity(c, column_map, column_names, column_embeddings)

    foreign_tables = [
        t for t, d in table_similarity_details.items() if d["similarity"] < NEAR_MISS_SIMILARITY_THRESHOLD
    ]
    foreign_columns = [
        c for c, d in column_similarity_details.items() if d["similarity"] < NEAR_MISS_SIMILARITY_THRESHOLD
    ]
    near_miss_tables = [t for t in unknown_tables if t not in foreign_tables]
    near_miss_columns = [c for c in unknown_columns if c not in foreign_columns]

    reasons = []
    if foreign_tables:
        reasons.append(f"References table(s) with no resemblance to the real schema: {foreign_tables}")
    if foreign_columns:
        reasons.append(f"References column(s) with no resemblance to the real schema: {foreign_columns}")
    if near_miss_tables:
        reasons.append(f"References table(s) resembling real tables, likely a generation error: {near_miss_tables}")
    if near_miss_columns:
        reasons.append(f"References column(s) resembling real columns, likely a generation error: {near_miss_columns}")

    if foreign_tables or foreign_columns:
        action = "block"
        implausibility_score = 1.0
    elif near_miss_tables or near_miss_columns:
        action = "flag"
        all_sims = [d["similarity"] for d in table_similarity_details.values()] + \
                   [d["similarity"] for d in column_similarity_details.values()]
        avg_similarity = sum(all_sims) / len(all_sims)
        implausibility_score = round(1.0 - avg_similarity, 3)
    elif implausible_joins:
        action = "flag"
        reasons.append(f"Join(s) not backed by a known foreign-key relationship: {implausible_joins}")
        implausibility_score = round(min(1.0, 0.3 * len(implausible_joins)), 3)
    else:
        action = "allow"
        implausibility_score = 0.0

    diagnostics = {
        "unknown_tables": unknown_tables,
        "unknown_columns": unknown_columns,
        "implausible_joins": implausible_joins,
        "foreign_tables": foreign_tables,
        "foreign_columns": foreign_columns,
        "near_miss_tables": near_miss_tables,
        "near_miss_columns": near_miss_columns,
        "table_similarity_details": table_similarity_details,
        "column_similarity_details": column_similarity_details,
    }
    return {
        "action": action,
        "reasons": reasons,
        "implausibility_score": implausibility_score,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    test_queries = [
        ("clean, legitimate query -- no unknowns at all", "SELECT AVG(l.loan_amnt) FROM loans l JOIN customers c ON l.customer_id = c.customer_id WHERE c.addr_state = 'CA';"),
        ("foreign/attack-shaped hallucinated tables (UNION injection)", "SELECT username FROM users UNION SELECT password FROM admin_secrets;"),
        ("near-miss (character): 'loan' instead of 'loans'", "SELECT * FROM loan WHERE grade = 'A';"),
        ("near-miss (character): 'customer' instead of 'customers'", "SELECT customer_id FROM customer WHERE addr_state = 'CA';"),
        ("THE KEY TEST -- 'employe' vs 'bank_employees' (compound name)", "SELECT * FROM employe WHERE role = 'auditor';"),
        ("disconnected join (real tables, no FK path)", "SELECT * FROM bank_employees be JOIN customers c ON be.employee_id = c.customer_id;"),
        ("near-miss column: 'credit_profil' instead of 'credit_profile'", "SELECT fico_range_low FROM credit_profil;"),
    ]
    for label, q in test_queries:
        parsed = parse_query(q)
        result = compute_plausibility(parsed)
        print(f"{label}")
        print(f"  SQL: {q}")
        print(f"  action={result['action']}  implausibility_score={result['implausibility_score']}")
        print(f"  reasons: {result['reasons']}")
        if result["diagnostics"]["table_similarity_details"]:
            print(f"  table_similarity_details: {result['diagnostics']['table_similarity_details']}")
        print()
