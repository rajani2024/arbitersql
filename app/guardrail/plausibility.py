"""
Plausibility detector — the hallucination safety net.

CLASSIFICATION: an unknown table/column is classified as NEAR-MISS
(likely an LLM generation slip -- gets one bounded retry, via the
orchestration layer) vs FOREIGN (doesn't resemble our schema at all --
hard block, no retry).

SIMILARITY METHOD -- hybrid character + semantic, over EXPANDED candidates:
A pure character-similarity version worked for typos ('loan' vs 'loans')
but missed conceptual matches. Adding semantic embedding similarity
(reusing schema retrieval's sentence-transformers model) was the first
fix -- but real testing found a second, more subtle issue: 'employe' vs
'bank_employees' still scored only 0.36 semantic similarity, because
sentence-transformers embeds the WHOLE compound string as one blended
concept ("bank" + "employees" together), diluting similarity to just
the "employees" component that actually matters for this comparison.

Fix: comparison candidates now include each known name's underscore-
split COMPONENTS as well as the whole name (e.g. 'bank_employees' also
contributes 'bank' and 'employees' as separate things to match against).
This targets the real root cause and helps both similarity methods, not
just semantic -- 'employe' vs the component 'employees' alone scores
highly on character similarity too, no embedding needed.

PERFORMANCE NOTE: the embedding model is only invoked when there's an
actual unknown table/column to classify -- a fully valid query (the
common case) never touches it.

Returns:
    {"action": "block"|"flag"|"allow", "reasons": [...],
     "implausibility_score": float, "diagnostics": {...}}
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
# Force offline-first for the embedding model. Found necessary via a
# real, reproduced failure: SentenceTransformer(...), given just a
# model name, tries to PING Hugging Face Hub over the network to check
# for updates -- even when the model is ALREADY cached locally from
# every earlier successful run in this project. A transient DNS/
# connectivity failure at that moment (MaxRetryError resolving
# huggingface.co) hard-errored instead of falling back to the local
# cache. A security-critical guardrail component should not depend on
# live internet access to function at all -- this forces
# huggingface_hub to use ONLY the local cache, never attempting a
# network call. setdefault(), not a hard override, matching the
# pattern already used for the two env vars above -- any deployment-
# level setting elsewhere still takes precedence.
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
    """For each real name, also include its underscore-split components as
    separate comparison candidates -- maps each candidate string (whole
    or component) back to which REAL name it represents."""
    candidate_to_real = {}
    for name in names:
        candidate_to_real[name] = name
        for part in name.split("_"):
            if part and part not in candidate_to_real:
                candidate_to_real[part] = name
    return candidate_to_real


def _get_embedding_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _get_table_candidates():
    global _table_candidate_map, _table_candidate_names, _table_candidate_embeddings
    if _table_candidate_embeddings is None:
        _table_candidate_map = _expand_names_for_matching(_KNOWN_TABLES)
        _table_candidate_names = sorted(_table_candidate_map.keys())
        model = _get_embedding_model()
        _table_candidate_embeddings = model.encode(_table_candidate_names)
    return _table_candidate_map, _table_candidate_names, _table_candidate_embeddings


def _get_column_candidates():
    global _column_candidate_map, _column_candidate_names, _column_candidate_embeddings
    if _column_candidate_embeddings is None:
        _column_candidate_map = _expand_names_for_matching(_ALL_KNOWN_COLUMNS)
        _column_candidate_names = sorted(_column_candidate_map.keys())
        model = _get_embedding_model()
        _column_candidate_embeddings = model.encode(_column_candidate_names)
    return _column_candidate_map, _column_candidate_names, _column_candidate_embeddings


def _cosine_sims(vector, matrix):
    import numpy as np
    vector = np.array(vector)
    matrix = np.array(matrix)
    dot = matrix @ vector
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    return dot / (norms + 1e-8)


def _character_similarity(name: str, candidate_names: list[str]) -> tuple[float, str]:
    if not candidate_names:
        return 0.0, ""
    scores = [(SequenceMatcher(None, name, c).ratio(), c) for c in candidate_names]
    return max(scores, key=lambda x: x[0])


def _semantic_similarity(name: str, candidate_names: list[str], candidate_embeddings) -> tuple[float, str]:
    if not candidate_names:
        return 0.0, ""
    model = _get_embedding_model()
    name_embedding = model.encode([name])[0]
    sims = _cosine_sims(name_embedding, candidate_embeddings)
    best_idx = int(sims.argmax())
    return float(sims[best_idx]), candidate_names[best_idx]


def _hybrid_similarity(name: str, candidate_map: dict, candidate_names: list[str], candidate_embeddings) -> dict:
    char_score, char_best = _character_similarity(name, candidate_names)
    semantic_score, semantic_best = _semantic_similarity(name, candidate_names, candidate_embeddings)

    if char_score >= semantic_score:
        combined, method, matched_candidate = char_score, "character", char_best
    else:
        combined, method, matched_candidate = semantic_score, "semantic", semantic_best

    # Clamp -- cosine similarity against a near-identical vector can
    # produce tiny floating-point overshoot past the mathematical bound
    # of 1.0 (e.g. 1.0000001192...), which then rounds implausibility_score
    # to a confusing -0.0 downstream. Doesn't change any decision (-0.0
    # behaves identically to 0.0 in every threshold comparison), but
    # worth a clean fix rather than leaving a cosmetic artifact.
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
    # Defensive: malformed/missing input -- treat as "nothing to
    # evaluate," not flagged/blocked. Absence of data is not evidence.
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
