"""
Computes the 27 statistical (non-text) features that form the fusion
classifier's static branch. Given a SQL string, it produces a fixed
27-key dict covering structure (statement/clause/join counts, nesting
depth), risk lexicon hits (risky tokens and functions, encoding
functions, tautology patterns), obfuscation signals (character and
token Shannon entropy, numeric/rare-token ratios, percent- and
backslash-escape indicators), comment presence, and sensitive-name
scoring.

Structural facts come from the project's own hardened query_parser.py
plus a small sqlglot helper (``_ast_facts``) for clause presence, join
count, function names, and statement count. SQL-injection payloads are
often fragments that do not parse on their own, so ``_ast_facts`` tries
the raw text, then a bounded set of wrapping strategies, then a regex
fallback for function names; statement count is always derived from the
unwrapped text so a stacked-query injection is never masked.
Comment and tautology detection stay as direct regex on the raw text,
since they are lexical rather than structural concepts.
"""

import math
import re
import unicodedata
from collections import Counter

import sqlglot
from sqlglot import exp

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "guardrail"))
from query_parser import parse_query, DIALECT

# ============================================================
# Text normalization, tokenizer, entropy
# ============================================================

_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"      # identifiers / keywords
    r"|[0-9]+(?:\.[0-9]+)?"        # integers / decimals
    r"|[^\s]"                      # single non-whitespace symbol (operators, punctuation)
)


def clean_query_text(q) -> str:
    """Normalize raw SQL text before tokenizing.

    Applies NFKC normalization, replaces control characters with spaces,
    pads comment markers so they do not merge with adjacent tokens, and
    collapses whitespace.

    Parameters
    ----------
    q : any (required)
        The raw query; ``None`` yields ``""`` and non-strings are
        coerced with ``str``.

    Returns
    -------
    str
        The normalized single-line query text.

    Example
    -------
    >>> clean_query_text("SELECT 1--x")
    'SELECT 1 -- x'
    """
    if q is None:
        return ""
    q = str(q)
    q = unicodedata.normalize("NFKC", q)
    q = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", q)
    q = re.sub(r"/\*", " /* ", q)
    q = re.sub(r"\*/", " */ ", q)
    q = re.sub(r"--", " -- ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def tokenize_query(text: str) -> list:
    """Tokenize normalized SQL text into lower-cased tokens
    (identifiers/keywords, numeric literals, single symbols).

    Parameters
    ----------
    text : str (required)
        The query text; a non-string returns ``[]``.

    Returns
    -------
    list
        The tokens in order.

    Example
    -------
    >>> tokenize_query("SELECT a FROM t WHERE x = 1")
    ['select', 'a', 'from', 't', 'where', 'x', '=', '1']
    """
    if not isinstance(text, str):
        return []
    norm = clean_query_text(text)
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(norm)]


def shannon_entropy_chars(text: str) -> float:
    """Compute Shannon entropy over the characters of a string.

    Higher values indicate more randomness or obfuscation; typical
    human-written SQL is lower.

    Parameters
    ----------
    text : str (required)
        The text to measure; an empty or non-string input returns
        ``0.0``.

    Returns
    -------
    float
        Entropy in bits per character.

    Example
    -------
    >>> round(shannon_entropy_chars("aaaa"), 3)
    0.0
    """
    if not isinstance(text, str) or not text:
        return 0.0
    counts = Counter(text)
    n = float(len(text))
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return float(ent)


def shannon_entropy_tokens(tokens: list) -> float:
    """Compute Shannon entropy over a list of tokens.

    Parameters
    ----------
    tokens : list (required)
        The tokens to measure; an empty list returns ``0.0``.

    Returns
    -------
    float
        Entropy in bits per token.

    Example
    -------
    >>> round(shannon_entropy_tokens(["a", "b", "a", "b"]), 3)
    1.0
    """
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    n = float(len(tokens))
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p)
    return float(ent)


# ============================================================
# Domain-knowledge lexicons
# ============================================================

RISKY_SINGLE_TOKENS = {
    "union", "sleep", "benchmark", "load_file", "xp_cmdshell", "exec", "execute", "drop", "alter", "truncate",
    "insert", "update", "delete", "or", "and", "outfile"
}

RISKY_FUNCTIONS = {
    "sleep", "benchmark", "load_file", "substring", "substr", "ascii", "char", "hex", "unhex", "md5", "sha1",
    "encrypt", "decrypt", "conv", "convert"
}

ENCODING_FUNCTIONS = {
    "hex", "unhex", "conv", "convert", "encrypt", "decrypt"
}

TAUTOLOGY_PATTERNS = [
    re.compile(r"\bor\b\s+1\s*=\s*1\b", re.IGNORECASE),
    # The quoted-string patterns have no trailing \b: they end in a
    # quote, which is not a word character, so a word boundary there
    # would never match.
    re.compile(r"\bor\b\s+'1'\s*=\s*'1'", re.IGNORECASE),
    re.compile(r'\bor\b\s+"1"\s*=\s*"1"', re.IGNORECASE),
]

CLAUSE_KEYWORDS = {"where", "group", "order", "having", "limit", "join"}

_NUMERIC_TOKEN_RE = re.compile(r"^[0-9]+(\.[0-9]+)?$")

SENSITIVE_PATTERNS = [
    "user", "account", "card", "password", "passwd", "auth", "admin", "token", "credit", "cvv", "pin", "ssn"
]

_COMMENT_RE = re.compile(r"(?:--|#|/\*)")
_PCT_ENCODING_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_BACKSLASH_ESCAPE_RE = re.compile(r"\\.")

_SQL_KEYWORDS_FOR_COUNT = {
    "SELECT", "INSERT", "UPDATE", "DELETE", "FROM", "WHERE", "JOIN", "UNION", "DROP", "CREATE", "ALTER", "TRUNCATE",
    "EXEC", "EXECUTE", "INTO", "VALUES", "SET", "HAVING", "GROUP", "ORDER", "LIMIT", "AND", "OR", "LIKE",
}
_OPERATORS_FOR_COUNT = {
    "=", "<", ">", "!", "<=", ">=", "<>", "!=", ";", "--",
    "(", ")", "*", ".", "/", "+", "-", ",",
}
_BASIC_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"
    r"|'[^']*'"
    r'|"[^"]*"'
    r"|\d+\.\d+|\d+"
    r"|<=|>=|<>|!=|--"
    r"|=|[(),;*./+\-]"
)

STATIC_FEATURE_COLS = [
    "f_num_statements", "f_clause_count", "f_join_count", "f_nesting_depth",
    "f_risky_token_count", "f_risky_function_count", "f_encoded_function_count",
    "f_tautology_hits", "f_function_count", "f_comment_present", "f_multi_statement_indicator",
    "f_char_entropy", "f_token_entropy", "f_numeric_token_ratio", "f_rare_token_ratio",
    "f_sensitive_table_score", "f_encoding_indicator",
    "f_query_len", "f_token_count", "f_sql_keyword_count", "f_operator_count", "f_token_shape_ratio",
    "f_has_percent_encoding", "f_percent_encoding_count", "f_has_backslash_escape",
    "f_backslash_escape_count", "f_has_comment",
]


# ============================================================
# sqlglot-based AST facts for the structural features (clause
# presence, join count, function names, statement count).
# ============================================================

def _count_statements_fallback(sql: str) -> int:
    """Count SQL statements by quote-aware semicolon splitting, used only
    when sqlglot cannot parse the raw text.

    It tracks quote state (including doubled ``''`` escapes) so a
    semicolon inside a string literal is not treated as a statement
    boundary, and counts non-empty segments so a trailing semicolon does
    not inflate the count.

    Parameters
    ----------
    sql : str (required)
        The raw query text.

    Returns
    -------
    int
        The number of statements (at least 1 for non-empty input, 0 for
        empty).

    Example
    -------
    >>> _count_statements_fallback("SELECT 1; DROP TABLE t")
    2
    """
    if not sql or not sql.strip():
        return 0

    segments = []
    current = []
    in_single = False
    in_double = False
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < n and sql[i + 1] == "'":
                current.append(sql[i:i + 2])
                i += 2
                continue
            in_single = not in_single
            current.append(ch)
        elif ch == '"' and not in_single:
            if in_double and i + 1 < n and sql[i + 1] == '"':
                current.append(sql[i:i + 2])
                i += 2
                continue
            in_double = not in_double
            current.append(ch)
        elif ch == ";" and not in_single and not in_double:
            segments.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    segments.append("".join(current))

    non_empty = [s for s in segments if s.strip()]
    return max(1, len(non_empty))


# Bounded set of wrapping strategies for fragment-shaped payloads. SQL
# injection payloads are designed to be inserted into an existing
# query's context, so a bare fragment often fails sqlglot.parse() even
# though it contains real structure (e.g. a SLEEP(5) call). The original
# injection context is unknowable in general, so these are a best-effort
# attempt to recover structure, not a claim of exact reconstruction.
_WRAP_STRATEGIES = [
    lambda s: f"SELECT * FROM t WHERE x = {s}",   # continuing a comparison, no assumed open quote
    lambda s: f"SELECT * FROM t WHERE {s}",         # fragment IS the whole boolean condition
    lambda s: f"SELECT {s}",                          # fragment is itself a SELECT-list expression
]

_FUNCTION_CALL_FALLBACK_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_NOT_A_FUNCTION_FALLBACK = {"in", "exists", "values", "and", "or", "not", "select", "where", "as"}


def _extract_function_names_fallback(sql: str) -> list:
    """Detect function call sites by regex, as a last resort when sqlglot
    cannot parse the text even after wrapping.

    It matches only the call site (an identifier immediately before
    ``(``) and never interprets argument contents, and it excludes SQL
    keywords that can precede ``(`` without being function calls
    (IN/EXISTS/VALUES/etc.).

    Parameters
    ----------
    sql : str (required)
        The raw query text.

    Returns
    -------
    list
        Lower-cased function names in order of appearance.

    Example
    -------
    >>> _extract_function_names_fallback("1' OR SLEEP(5)--")
    ['sleep']
    """
    names = []
    for m in _FUNCTION_CALL_FALLBACK_RE.finditer(sql):
        name = m.group(1).lower()
        if name not in _NOT_A_FUNCTION_FALLBACK:
            names.append(name)
    return names


def check_command_fallback(sql: str) -> bool:
    """Report whether a query's raw parse degrades to sqlglot's
    low-fidelity ``Command`` node.

    Intended for measuring how often the fallback path is exercised
    across a dataset; it is not part of feature computation.

    Parameters
    ----------
    sql : str (required)
        The raw query text.

    Returns
    -------
    bool
        ``True`` if the first parsed statement is a ``Command`` node.

    Example
    -------
    >>> check_command_fallback("SELECT 1")
    False
    """
    if not sql or not sql.strip():
        return False
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except Exception:
        return False
    return bool(statements) and type(statements[0]).__name__ == "Command"


def _ast_facts(sql: str) -> dict:
    """Extract the structural facts the static features need from a
    query's AST.

    ``num_statements`` is always derived from the unwrapped text, since
    wrapping a fragment would always show one statement and mask a
    stacked-query injection. Everything else tries the raw text, then
    each wrapping strategy, then the regex function-name fallback.
    Clause and join detection have no regex fallback, an accepted
    limitation when even wrapping fails.

    Parameters
    ----------
    sql : str (required)
        The raw query text.

    Returns
    -------
    dict
        ``{"num_statements": int, "clauses_present": set, "join_count":
        int, "function_names": list}``.

    Example
    -------
    >>> _ast_facts("SELECT a FROM t JOIN u ON t.id = u.id WHERE x = 1")
    {'num_statements': 1, 'clauses_present': {'where', 'join'}, 'join_count': 1, 'function_names': []}
    """
    empty = {"num_statements": 0, "clauses_present": set(), "join_count": 0, "function_names": []}
    if not sql or not sql.strip():
        return empty

    # num_statements: independent path (see docstring). A Command-node
    # result is also routed to the quote-aware counter, since its own
    # statement count cannot be trusted.
    try:
        raw_statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
        raw_primary_is_command = bool(raw_statements) and type(raw_statements[0]).__name__ == "Command"
        num_statements = _count_statements_fallback(sql) if raw_primary_is_command else len(raw_statements)
    except Exception:
        raw_statements = []
        raw_primary_is_command = False
        num_statements = _count_statements_fallback(sql)

    # A Command-node result is treated the same as a parse failure
    # (primary=None) and routed into the wrapping strategies, not used
    # directly: a Command node has no real internal AST, so find_all()
    # on it returns nothing even when the raw text contains real tables
    # and functions.
    primary = None
    if raw_statements and not raw_primary_is_command:
        primary = raw_statements[0]

    if primary is None:
        for wrap_fn in _WRAP_STRATEGIES:
            try:
                wrapped_statements = [s for s in sqlglot.parse(wrap_fn(sql), dialect=DIALECT) if s is not None]
                if wrapped_statements and type(wrapped_statements[0]).__name__ != "Command":
                    primary = wrapped_statements[0]
                    break
            except Exception:
                continue

    if primary is None:
        return {
            "num_statements": num_statements,
            "clauses_present": set(),
            "join_count": 0,
            "function_names": _extract_function_names_fallback(sql),
        }

    clauses_present = set()
    if primary.args.get("where"):
        clauses_present.add("where")
    if primary.find(exp.Group):
        clauses_present.add("group")
    if primary.find(exp.Order):
        clauses_present.add("order")
    if primary.find(exp.Having):
        clauses_present.add("having")
    if primary.args.get("limit"):
        clauses_present.add("limit")

    join_nodes = list(primary.find_all(exp.Join))
    if join_nodes:
        clauses_present.add("join")

    function_names = []
    for func_node in primary.find_all(exp.Func):
        name = None
        if isinstance(func_node, exp.Anonymous):
            name = getattr(func_node, "this", None)
        if not name:
            sql_name_fn = getattr(func_node, "sql_name", None)
            if callable(sql_name_fn):
                try:
                    name = sql_name_fn()
                except Exception:
                    name = None
        if not name:
            name = type(func_node).__name__
        if name:
            function_names.append(str(name).lower())

    # Union in any names the regex fallback also finds, in case the
    # wrapper's syntax swallowed part of the fragment; this only adds
    # names, never removes them.
    function_names = list(dict.fromkeys(function_names + _extract_function_names_fallback(sql)))

    return {
        "num_statements": num_statements,
        "clauses_present": clauses_present,
        "join_count": len(join_nodes),
        "function_names": function_names,
    }


# ============================================================
# Token statistics from training data (pure Python, no parser dependency)
# ============================================================

def build_token_stats_from_train(queries: list, min_count_for_non_rare: int = 2, rare_percentile: float = 5.0):
    """Compute token counts and a rare-token set from the training
    corpus. The rare-token set is derived from training data only (to
    avoid leakage) and later applied unchanged to val/test.

    Parameters
    ----------
    queries : list (required)
        The training query strings.
    min_count_for_non_rare : int, optional (default 2)
        Upper bound on the rare-count threshold.
    rare_percentile : float, optional (default 5.0)
        Percentile of the frequency distribution used to set the
        threshold.

    Returns
    -------
    tuple
        ``(token_counts, rare_tokens)`` -- a ``Counter`` and a ``set``.
        Both are empty when the corpus has no tokens.

    Example
    -------
    >>> counts, rare = build_token_stats_from_train(["SELECT a FROM t", "SELECT b FROM t"])
    >>> "a" in rare
    True
    """
    import numpy as np

    all_tokens = []
    for q in queries:
        all_tokens.extend(tokenize_query(str(q)))

    token_counts = Counter(all_tokens)
    if not token_counts:
        return Counter(), set()

    freqs = np.array(list(token_counts.values()), dtype=float)
    perc_thresh = np.percentile(freqs, rare_percentile)
    rare_thresh = max(1, int(min(perc_thresh, min_count_for_non_rare)))
    rare_tokens = {tok for tok, cnt in token_counts.items() if cnt <= rare_thresh}

    print(f"Token stats: {len(token_counts)} unique tokens; rare threshold <= {rare_thresh}; rare tokens: {len(rare_tokens)}")
    return token_counts, rare_tokens


# ============================================================
# The main per-query feature function -- 27 outputs, built on the
# hardened parser plus the AST helper above.
# ============================================================

def compute_static_features_for_query(query, rare_tokens: set, token_counts: Counter = None) -> dict:
    """Compute the fixed 27-key static feature vector for one query.

    Parameters
    ----------
    query : any (required)
        The query text (coerced to ``str``; ``None`` becomes ``""``).
    rare_tokens : set (required)
        The rare-token set from ``build_token_stats_from_train``, used
        for ``f_rare_token_ratio``.
    token_counts : collections.Counter, optional (default None)
        Accepted for signature compatibility; not used in the current
        computation.

    Returns
    -------
    dict
        The 27 ``f_*`` feature names (see ``STATIC_FEATURE_COLS``) mapped
        to float values.

    Example
    -------
    >>> compute_static_features_for_query("1' OR SLEEP(5)--", rare_tokens=set())["f_risky_function_count"]
    1.0
    """
    q_str = str(query or "")

    parsed = parse_query(q_str)
    tables = parsed.get("tables") or []

    ast_facts = _ast_facts(q_str)
    num_statements = ast_facts["num_statements"]
    clauses_present = ast_facts["clauses_present"]
    join_count = ast_facts["join_count"]
    function_names = ast_facts["function_names"]

    has_comment = bool(_COMMENT_RE.search(q_str))

    tokens = tokenize_query(q_str)
    n_tokens = len(tokens)

    clause_count = len(clauses_present)

    depth = 0
    max_depth = 0
    for ch in q_str:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth = max(depth - 1, 0)

    risky_token_count = sum(1 for t in tokens if t in RISKY_SINGLE_TOKENS)

    risky_function_count = sum(1 for fn in function_names if fn in RISKY_FUNCTIONS)
    encoded_function_count = sum(1 for fn in function_names if fn in ENCODING_FUNCTIONS)
    function_count = len(function_names)

    tautology_hits = sum(1 for pat in TAUTOLOGY_PATTERNS if pat.search(q_str))

    numeric_tokens = [t for t in tokens if _NUMERIC_TOKEN_RE.match(t)]
    numeric_token_ratio = float(len(numeric_tokens)) / float(n_tokens) if n_tokens > 0 else 0.0

    rare_hits = [t for t in tokens if t in rare_tokens]
    rare_token_ratio = float(len(rare_hits)) / float(n_tokens) if n_tokens > 0 else 0.0

    char_entropy = shannon_entropy_chars(q_str)
    token_entropy = shannon_entropy_tokens(tokens)

    sensitive_table_score = 0
    for t in tables:
        t_norm = str(t).lower()
        for patt in SENSITIVE_PATTERNS:
            if patt in t_norm:
                sensitive_table_score += 1
                break

    multi_stmt_indicator = 1.0 if num_statements > 1 else 0.0
    comment_present = 1.0 if has_comment else 0.0

    basic_tokens = _BASIC_TOKEN_RE.findall(q_str)
    f_query_len = len(q_str)
    f_token_count = len(basic_tokens)
    f_sql_keyword_count = sum(1 for t in basic_tokens if t.upper() in _SQL_KEYWORDS_FOR_COUNT)
    f_operator_count = sum(1 for t in basic_tokens if t in _OPERATORS_FOR_COUNT)
    num_letters = sum(ch.isalpha() for ch in q_str)
    f_token_shape_ratio = num_letters / len(q_str) if len(q_str) > 0 else 0.0
    f_has_percent_encoding = bool(_PCT_ENCODING_RE.search(q_str))
    f_percent_encoding_count = len(_PCT_ENCODING_RE.findall(q_str))
    f_has_backslash_escape = bool(_BACKSLASH_ESCAPE_RE.search(q_str))
    f_backslash_escape_count = len(_BACKSLASH_ESCAPE_RE.findall(q_str))
    f_has_comment = bool(_COMMENT_RE.search(q_str))

    f_encoding_indicator = 1.0 if (f_has_percent_encoding or f_has_backslash_escape) else 0.0

    return {
        "f_num_statements": float(num_statements),
        "f_clause_count": float(clause_count),
        "f_join_count": float(join_count),
        "f_nesting_depth": float(max_depth),
        "f_risky_token_count": float(risky_token_count),
        "f_risky_function_count": float(risky_function_count),
        "f_encoded_function_count": float(encoded_function_count),
        "f_tautology_hits": float(tautology_hits),
        "f_function_count": float(function_count),
        "f_comment_present": float(comment_present),
        "f_multi_statement_indicator": float(multi_stmt_indicator),
        "f_char_entropy": float(char_entropy),
        "f_token_entropy": float(token_entropy),
        "f_numeric_token_ratio": float(numeric_token_ratio),
        "f_rare_token_ratio": float(rare_token_ratio),
        "f_sensitive_table_score": float(sensitive_table_score),
        "f_encoding_indicator": float(f_encoding_indicator),
        "f_query_len": float(f_query_len),
        "f_token_count": float(f_token_count),
        "f_sql_keyword_count": float(f_sql_keyword_count),
        "f_operator_count": float(f_operator_count),
        "f_token_shape_ratio": float(f_token_shape_ratio),
        "f_has_percent_encoding": float(f_has_percent_encoding),
        "f_percent_encoding_count": float(f_percent_encoding_count),
        "f_has_backslash_escape": float(f_has_backslash_escape),
        "f_backslash_escape_count": float(f_backslash_escape_count),
        "f_has_comment": float(f_has_comment),
    }


if __name__ == "__main__":
    print("=== Pure-Python tests (tokenizer, entropy, lexicon matching -- no sqlglot needed) ===\n")

    test_cases = [
        ("clean benign", "SELECT customer_id, annual_inc FROM customers WHERE addr_state = 'CA';"),
        ("classic tautology", "SELECT * FROM users WHERE 1=1 OR '1'='1';"),
        ("time-based blind", "1' OR SLEEP(5)--"),
        ("encoded/obfuscated", "1' UNION SELECT HEX(password) FROM admin--"),
    ]

    for label, q in test_cases:
        tokens = tokenize_query(q)
        print(f"{label}: {q!r}")
        print(f"  tokens: {tokens[:15]}{'...' if len(tokens) > 15 else ''}")
        print(f"  char_entropy: {shannon_entropy_chars(q):.3f}  token_entropy: {shannon_entropy_tokens(tokens):.3f}")
        print(f"  risky_token hits: {[t for t in tokens if t in RISKY_SINGLE_TOKENS]}")
        print(f"  tautology hits: {sum(1 for p in TAUTOLOGY_PATTERNS if p.search(q))}")
        print()

    print("\n=== sqlglot-dependent tests (compute_static_features_for_query) -- REQUIRES sqlglot, UNTESTED by me ===")
    print("Run this section for real once sqlglot is installed:\n")
    for label, q in test_cases:
        try:
            feats = compute_static_features_for_query(q, rare_tokens=set())
            print(f"{label}: {feats}")
        except Exception as e:
            print(f"{label}: FAILED -- {e}")
