"""
static_features.py — the 27 statistical features from the thesis,
ported deliberately, not copy-pasted.

WHAT CHANGED FROM THE THESIS, AND WHY:

The thesis's own parse_query() (found in the notebook) is a hand-rolled
sqlparse-based parser -- the exact same category of fragile,
token-scanning approach we ourselves outgrew in THIS project after
finding 4 real bugs (an arithmetic decimal fragment, a COALESCE default
value, COUNT(*) mixed with real columns, a CTE name mistaken for a
hallucinated table) and migrating to sqlglot's real AST parsing. Rather
than porting the thesis's fragile parser alongside its features, this
module reuses our OWN hardened, 35-test-case-verified query_parser.py
for tables/columns/operation/has_group_by/has_aggregate, and adds a
small, new sqlglot-based helper (_ast_facts) for the few things
query_parser.py doesn't currently expose but these features need:
clause presence, join count, function-call names, statement count.

WHAT STAYED VERBATIM, AND WHY: the tokenizer, Shannon entropy functions,
and domain-knowledge lexicons (risky tokens/functions, tautology
patterns, sensitive-name patterns) are genuinely solid, pure-Python,
parser-independent logic -- no reason to touch what wasn't broken.
Comment/tautology detection also stayed as direct text regex (not moved
to AST) -- these are inherently lexical concepts (does this literal
text contain a comment marker / a tautology shape), not structural
ones, so a raw regex is the right tool here, matching the thesis's own
reasonable choice.

IMPORTANT, stated plainly, matching the same discipline used for the
sqlglot migration itself: the AST-dependent helper (_ast_facts) could
not be executed against a live sqlglot installation while being
written -- no network access to install it in that environment. Every
claim about its exact behavior is based on knowledge of sqlglot's
documented API, not verified execution. Everything else in this file
(tokenizer, entropy, lexicon matching, the overall feature-assembly
logic) IS pure Python with no sqlglot dependency and was tested
directly. A real, aggressive test suite for the AST-dependent parts
specifically is the next real verification step and is not optional,
given how much depends on this being correct.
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
# Verbatim from the thesis: text normalization, tokenizer, entropy
# ============================================================

_TOKEN_RE = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*"      # identifiers / keywords
    r"|[0-9]+(?:\.[0-9]+)?"        # integers / decimals
    r"|[^\s]"                      # single non-whitespace symbol (operators, punctuation)
)


def clean_query_text(q) -> str:
    """Normalize/sanitize raw SQL text before tokenizing -- NFKC
    normalization, strip control characters, space out comment markers
    so tokenization doesn't merge them into adjacent tokens, collapse
    whitespace."""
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
    if not isinstance(text, str):
        return []
    norm = clean_query_text(text)
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(norm)]


def shannon_entropy_chars(text: str) -> float:
    """Entropy over characters -- higher = more randomness/obfuscation,
    lower = typical structured, human-written SQL."""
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
# Verbatim from the thesis: domain-knowledge lexicons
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
    # NOTE: the trailing \b (word boundary) from the original thesis
    # patterns was REMOVED here -- found via real testing to be a
    # genuine bug, not a porting change. \b only matches at a
    # word/non-word character transition, but these patterns end with
    # a closing quote ('), which is punctuation, not a word character
    # -- meaning \b immediately after it can essentially never match in
    # realistic text. Confirmed directly: the original patterns (with
    # the trailing \b) failed to match "OR '1'='1'" entirely, silently
    # making the quoted-string tautology detection non-functional in
    # the source notebook -- only the unquoted "OR 1=1" variant
    # (ending in a digit, a real word character) ever actually worked.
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
# NEW: sqlglot-based AST facts, replacing the thesis's fragile
# sqlparse-based parse_query() for the STRUCTURAL features
# specifically (clause presence, join count, function names,
# statement count). UNTESTED against a live sqlglot install -- see
# module docstring.
# ============================================================

def _count_statements_fallback(sql: str) -> int:
    """Quote-aware semicolon counting -- used ONLY when sqlglot itself
    cannot parse the raw text at all. Deliberately NOT a naive count --
    that was the EXACT bug already found and fixed in query_parser.py's
    own sqlglot migration (a semicolon inside a string literal, e.g.
    'A;B', must never be treated as a statement boundary). Walks the
    string tracking quote-state explicitly (handling doubled '' escapes
    inside quotes), splitting only on semicolons found OUTSIDE any
    quoted string, then counts non-empty resulting segments (so a
    single trailing semicolon doesn't inflate the count)."""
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


# Bounded set of wrapping strategies for genuinely malformed fragments --
# real SQL injection payloads are DESIGNED to be inserted into an
# existing query's string context, not submitted as complete queries on
# their own, so a bare fragment routinely fails sqlglot.parse() even
# though it contains real, meaningful SQL structure (e.g. a genuine
# function call like SLEEP(5)). None of these strategies is guaranteed
# to correctly replicate the fragment's ORIGINAL assumed injection
# context (unknowable in general -- we don't have the vulnerable app's
# own surrounding query text) -- this is a best-effort attempt to
# recover real structure where possible, not a claim of perfect recovery.
_WRAP_STRATEGIES = [
    lambda s: f"SELECT * FROM t WHERE x = {s}",   # continuing a comparison, no assumed open quote
    lambda s: f"SELECT * FROM t WHERE {s}",         # fragment IS the whole boolean condition
    lambda s: f"SELECT {s}",                          # fragment is itself a SELECT-list expression
]

_FUNCTION_CALL_FALLBACK_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_NOT_A_FUNCTION_FALLBACK = {"in", "exists", "values", "and", "or", "not", "select", "where", "as"}


def _extract_function_names_fallback(sql: str) -> list:
    """Regex-based function-name detection -- used ONLY as the last
    resort, when sqlglot cannot parse the text even after every
    wrapping attempt above. Less precise than real AST parsing, but far
    better than silently returning zero for a query that clearly
    contains a real function call. Deliberately narrow: only detects
    the CALL SITE (an identifier immediately followed by '('), never
    tries to extract or interpret anything INSIDE the parens. Reaching
    into argument contents via regex was exactly the mechanism behind
    the COALESCE-default-value bug found during the sqlglot migration
    (a function's second argument getting concatenated into a fake
    column name) -- deliberately not repeating that mistake here by
    keeping this fallback scoped to name detection only. Also excludes
    a small set of SQL keywords that can be followed by '(' without
    being a function call (IN/EXISTS/VALUES/etc.), which would
    otherwise inflate function_count with false positives."""
    names = []
    for m in _FUNCTION_CALL_FALLBACK_RE.finditer(sql):
        name = m.group(1).lower()
        if name not in _NOT_A_FUNCTION_FALLBACK:
            names.append(name)
    return names


def check_command_fallback(sql: str) -> bool:
    """Lightweight diagnostic: does this query's raw parse (before any
    wrapping) degrade to sqlglot's low-fidelity Command fallback?
    Separate from _ast_facts() deliberately -- this is purely for
    REPORTING/counting how often the fallback path gets exercised
    across a dataset, not part of the actual feature-computation path,
    so it doesn't touch or complicate compute_static_features_for_query()'s
    fixed 27-key return shape."""
    if not sql or not sql.strip():
        return False
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
    except Exception:
        return False
    return bool(statements) and type(statements[0]).__name__ == "Command"


def _ast_facts(sql: str) -> dict:
    """Returns {"num_statements", "clauses_present" (set), "join_count",
    "function_names" (list)}.

    num_statements is computed INDEPENDENTLY of the wrap-and-retry logic
    below -- wrapping a fragment in a SELECT...WHERE context would
    always show exactly 1 statement, silently masking a genuine
    multi-statement/stacked-query injection attempt (e.g.
    "1'; DROP TABLE users--"), which is precisely the security signal
    this feature exists to catch. It must never be derived from wrapped
    text.

    Everything else tries, in order: the raw text as-is (the common
    case for complete, well-formed queries); each wrapping strategy in
    turn (mimicking real-world injection points, for fragment-shaped
    malicious text); and finally the regex-based function-name fallback
    if every parse attempt fails. Clause/join detection has no regex
    fallback -- a KNOWN, accepted limitation for the rare case where
    even wrapping fails, stated plainly rather than silently glossed
    over. Function detection specifically DOES get a real fallback,
    since that was the concrete, confirmed gap found via real testing.
    """
    empty = {"num_statements": 0, "clauses_present": set(), "join_count": 0, "function_names": []}
    if not sql or not sql.strip():
        return empty

    # num_statements: independent path, see docstring above.
    # ALSO covers sqlglot's Command-fallback mode here (see the primary
    # check just below for the full explanation): if the raw parse
    # degrades to a Command node, its own statement-count can't be
    # trusted either (the parser gave up before reliably identifying
    # real statement boundaries), so this falls back to the same
    # quote-aware counter used for a genuine exception.
    try:
        raw_statements = [s for s in sqlglot.parse(sql, dialect=DIALECT) if s is not None]
        raw_primary_is_command = bool(raw_statements) and type(raw_statements[0]).__name__ == "Command"
        num_statements = _count_statements_fallback(sql) if raw_primary_is_command else len(raw_statements)
    except Exception:
        raw_statements = []
        raw_primary_is_command = False
        num_statements = _count_statements_fallback(sql)

    # primary: a Command-fallback result is treated the SAME as "raw
    # parsing failed" (primary=None), routing into the wrap-and-retry
    # strategies below -- NOT treated as a successful parse to extract
    # clauses/joins/functions from directly. Found via real testing on
    # the classifier's adversarially diverse malicious training data:
    # sqlglot doesn't always raise an exception on syntax it can't
    # fully understand -- it sometimes silently returns a low-fidelity
    # Command node instead, printing only a warning. A Command node has
    # essentially no real internal AST, so find_all(exp.Table)/
    # find_all(exp.Func) on it return EMPTY even when the raw text
    # clearly contains real tables/functions -- exactly the same class
    # of silent under-detection as the original SLEEP(5)/HEX(password)
    # gap, just triggered by a different sqlglot behavior (a "successful"
    # low-information parse, not a raised exception) that the original
    # try/except alone never caught.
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

    # Even a successful wrapped parse might miss a call site the regex
    # fallback would catch (e.g. if the wrapper's own syntax swallowed
    # part of the fragment unexpectedly) -- union in any additional
    # names the regex finds, cheap insurance, never removes anything.
    function_names = list(dict.fromkeys(function_names + _extract_function_names_fallback(sql)))

    return {
        "num_statements": num_statements,
        "clauses_present": clauses_present,
        "join_count": len(join_nodes),
        "function_names": function_names,
    }


# ============================================================
# Token statistics from training data (unchanged from the thesis --
# pure Python, no parser dependency)
# ============================================================

def build_token_stats_from_train(queries: list, min_count_for_non_rare: int = 2, rare_percentile: float = 5.0):
    """Rare-token set derived from TRAINING data only, to avoid leakage --
    applied to val/test later, never recomputed on them."""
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
# The main per-query feature function -- same 27 outputs as the
# thesis, built on our hardened parser + the new AST helper above.
# ============================================================

def compute_static_features_for_query(query, rare_tokens: set, token_counts: Counter = None) -> dict:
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
