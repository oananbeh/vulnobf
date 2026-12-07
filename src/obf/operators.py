"""Five source-level obfuscation operators for C/C++ functions plus two normalizers.

Every operator maps (source, rng) -> source and is deterministic given the rng seed. Operators are lexer-based
(no external parser), conservative (skip a site when its safety is unclear) and never change the token stream inside
preprocessor lines. Applicability is reported by whether the output differs from the input.
"""
import hashlib
import random
import re

from .lexer import (KEYWORDS, Tok, detokenize, find_body, is_wellformed, sig_indices, tokenize)

OPS = ["rename", "strenc", "deadcode", "opaque", "flatten"]
COMPOSE_ORDER = ["rename", "strenc", "opaque", "deadcode", "flatten"]

_NOT_TYPE_PREV = {"return", "else", "case", "goto", "sizeof", "new", "delete", "throw", "typeof", "defined",
                  "operator", "co_return", "co_await", "co_yield", "do", "typedef", "using", "namespace",
                  "public", "private", "protected", "if", "while", "for", "switch", "and", "or", "not"}
_TAG_KW = {"struct", "union", "enum", "class", "typename"}
_STMT_KW = KEYWORDS


def make_rng(key: str, op: str, seed: int = 0) -> random.Random:
    h = hashlib.sha256(f"{seed}|{op}|{key}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


# ---------------------------------------------------------------- helpers
def _next_sig(toks, sig, k):
    return toks[sig[k + 1]] if k + 1 < len(sig) else None


def _prev_sig(toks, sig, k):
    return toks[sig[k - 1]] if k > 0 else None


def _pp_identifiers(toks):
    names = set()
    for t in toks:
        if t.kind == "pp":
            names.update(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", t.text))
    return names


def declared_names(toks):
    """Heuristic set of parameter/local variable names of the function. Conservative."""
    sig = sig_indices(toks)
    body = find_body(toks)
    if body is None:
        return set(), None
    excluded = _pp_identifiers(toks)
    called, tagged = set(), set()
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind != "ident":
            continue
        nx = _next_sig(toks, sig, k)
        pv = _prev_sig(toks, sig, k)
        if nx is not None and nx.text in ("(", "::") or (nx is not None and nx.text == "{" and pv is not None and pv.text == ")"):
            called.add(t.text)
        if pv is not None and pv.text in _TAG_KW:
            tagged.add(t.text)
        if pv is not None and pv.text in ("::",):
            tagged.add(t.text)
    # function name: identifier right before the '(' that opens the parameter list of the signature
    sig_before_body = [i for i in sig if i < body[0]]
    fname = None
    for k, i in enumerate(sig_before_body):
        if toks[i].text == "(" and k > 0 and toks[sig_before_body[k - 1]].kind == "ident":
            fname = toks[sig_before_body[k - 1]].text
            break
    names = set()
    elig = eligible_indices(toks, sig, body)
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind != "ident" or t.text in _STMT_KW or i not in elig:
            continue
        pv, nx = _prev_sig(toks, sig, k), _next_sig(toks, sig, k)
        if pv is None or nx is None:
            continue
        if pv.text in (".", "->", "::") or nx.text == "::":
            continue
        # walk back over pointer/reference declarator marks to find the type-ish token
        b = k - 1
        while b >= 0 and toks[sig[b]].text in ("*", "&", "&&"):
            b -= 1
        if b < 0:
            continue
        tp = toks[sig[b]]
        type_like = (tp.kind == "ident" and tp.text not in _NOT_TYPE_PREV) or tp.text == ">"
        if tp.kind == "ident" and tp.text in _NOT_TYPE_PREV:
            type_like = False
        if not type_like:
            continue
        if nx.text not in ("=", ";", ",", "[", ")", "{") or (nx.text == "{" and False):
            continue
        if nx.text == "," or nx.text == ")":
            # only a declaration if inside the parameter list (signature) or a declaration statement start
            in_sig = i < body[0]
            if not in_sig and not _starts_decl_statement(toks, sig, k):
                continue
        if nx.text == "{":
            continue
        names.add(t.text)
        # additional declarators: int a, b;
        if i > body[0]:
            names.update(_more_declarators(toks, sig, k))
    names -= excluded
    names -= called
    names -= tagged
    names -= {fname} if fname else set()
    names = {n for n in names if n not in _STMT_KW and not n.isupper()}
    return names, body


def _starts_decl_statement(toks, sig, k):
    """True if the identifier at sig index k belongs to a statement of the form '<type> name ...;'."""
    b = k - 1
    while b >= 0 and toks[sig[b]].text in ("*", "&"):
        b -= 1
    # walk back to the statement start (previous ';', '{', '}', or '(' of a for header)
    j = b
    while j >= 0 and toks[sig[j]].text not in (";", "{", "}", "("):
        j -= 1
    first = toks[sig[j + 1]] if j + 1 < len(sig) else None
    return first is not None and first.kind == "ident" and first.text not in _NOT_TYPE_PREV


def _more_declarators(toks, sig, k):
    out = set()
    depth = 0
    j = k + 1
    while j < len(sig):
        t = toks[sig[j]]
        if t.text in "([{":
            depth += 1
        elif t.text in ")]}":
            depth -= 1
            if depth < 0:
                break
        elif t.text == ";" and depth == 0:
            break
        elif t.text == "," and depth == 0:
            m = j + 1
            while m < len(sig) and toks[sig[m]].text in ("*", "&"):
                m += 1
            if m + 1 < len(sig) and toks[sig[m]].kind == "ident" and toks[sig[m + 1]].text in ("=", ",", ";", "["):
                if toks[sig[m]].text not in _STMT_KW:
                    out.add(toks[sig[m]].text)
        j += 1
    return out


def _rename_tokens(toks, mapping):
    sig = sig_indices(toks)
    body = find_body(toks)
    elig = eligible_indices(toks, sig, body) if body else set(sig)
    out = list(toks)
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind == "ident" and t.text in mapping and i in elig:
            pv, nx = _prev_sig(toks, sig, k), _next_sig(toks, sig, k)
            if pv is not None and pv.text in (".", "->", "::"):
                continue
            if nx is not None and nx.text == "::":
                continue
            out[i] = Tok("ident", mapping[t.text])
    return out


def _all_idents(toks):
    return {t.text for t in toks if t.kind == "ident"}


# ---------------------------------------------------------------- O1 rename
def op_rename(src, rng):
    toks = tokenize(src)
    names, body = declared_names(toks)
    if not names:
        return src
    used = _all_idents(toks)
    mapping = {}
    for n in sorted(names):
        while True:
            cand = "v" + "".join(rng.choice("0123456789abcdef") for _ in range(6))
            if cand not in used:
                used.add(cand)
                mapping[n] = cand
                break
    return detokenize(_rename_tokens(toks, mapping))


# ---------------------------------------------------------------- O2 string encoding
_SIMPLE_ESC = {"n": 10, "t": 9, "r": 13, "\\": 92, "'": 39, '"': 34, "?": 63, "a": 7, "b": 8, "f": 12, "v": 11}


def unescape_c_string(lit: str):
    """Decode a plain C string literal (with quotes) to bytes; None when it uses \\u, \\U or unknown escapes."""
    body = lit[1:-1]
    out = bytearray()
    i = 0
    while i < len(body):
        c = body[i]
        if c != "\\":
            out += c.encode("utf-8")
            i += 1
            continue
        i += 1
        if i >= len(body):
            return None
        e = body[i]
        if e in _SIMPLE_ESC:
            out.append(_SIMPLE_ESC[e])
            i += 1
        elif e in "01234567":
            j = i
            while j < len(body) and j < i + 3 and body[j] in "01234567":
                j += 1
            out.append(int(body[i:j], 8) & 0xFF)
            i = j
        elif e == "x":
            j = i + 1
            while j < len(body) and body[j] in "0123456789abcdefABCDEF":
                j += 1
            if j == i + 1:
                return None
            out.append(int(body[i + 1:j], 16) & 0xFF)
            i = j
        else:
            return None
    return bytes(out)


def op_strenc(src, rng):
    toks = tokenize(src)
    sig = sig_indices(toks)
    changed = False
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind != "string":
            continue
        pv = _prev_sig(toks, sig, k)
        if pv is not None and pv.text == "extern":
            continue
        # skip prefixed (L"", u8"", R"") literals: prefix ident directly adjacent
        if i > 0 and toks[i - 1].kind == "ident" and toks[i - 1].text in ("L", "u", "U", "u8", "R", "LR", "uR", "UR", "u8R"):
            continue
        data = unescape_c_string(t.text)
        if data is None or len(data) == 0:
            continue
        toks[i] = Tok("string", '"' + "".join("\\x%02x" % b for b in data) + '"')
        changed = True
    return detokenize(toks) if changed else src


# ---------------------------------------------------------------- block kinds (needed by O3)
def _def_flags(toks, sig):
    """dict token-index -> True when the token lies inside a struct/union/enum/class definition body."""
    stack = []
    flag = {}
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind == "punct" and t.text == "{":
            is_def = bool(stack and stack[-1])
            if not is_def:
                j = k - 1
                while j >= 0 and toks[sig[j]].text not in (";", "{", "}", ")", "=", "(", ","):
                    if toks[sig[j]].kind == "ident" and toks[sig[j]].text in _TAG_KW - {"typename"}:
                        is_def = True
                        break
                    j -= 1
            stack.append(is_def)
        elif t.kind == "punct" and t.text == "}":
            if stack:
                stack.pop()
        flag[i] = bool(stack and stack[-1])
    return flag


def eligible_indices(toks, sig, body):
    """Token indices where locals/parameters may be recognized or renamed: the parameter list and the body,
    excluding struct/union/enum definition bodies."""
    before = [i for i in sig if i < body[0]]
    start = 0
    for n, i in enumerate(before):
        if toks[i].text in (";", "}"):
            start = n + 1
    popen = pclose = None
    for n in range(start, len(before)):
        if toks[before[n]].text == "(" and n > 0 and toks[before[n - 1]].kind == "ident":
            popen = before[n]
            depth = 0
            for m in range(n, len(before)):
                tx = toks[before[m]].text
                depth += tx == "("
                depth -= tx == ")"
                if depth == 0:
                    pclose = before[m]
                    break
            break
    flags = _def_flags(toks, sig)
    ok = set()
    for i in sig:
        if flags.get(i):
            continue
        if body[0] < i < body[1] or (popen is not None and pclose is not None and popen < i < pclose):
            ok.add(i)
    return ok


def _block_kinds(toks, sig):
    """Return dict sig-index -> kind ('STMT' or 'AGG') for each '{' and a per-token innermost kind list."""
    kinds = {}
    stack = []
    inner = {}
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind == "punct" and t.text == "{":
            pv = _prev_sig(toks, sig, k)
            if stack and stack[-1] == "AGG":
                kd = "AGG"
            elif pv is None or pv.text in (")", ";", "{", "}", ":", "else", "do", "try"):
                kd = "STMT"
            else:
                kd = "AGG"
            stack.append(kd)
            kinds[i] = kd
        elif t.kind == "punct" and t.text == "}":
            if stack:
                stack.pop()
        inner[i] = stack[-1] if stack else None
    return kinds, inner


_DEAD = [
    "if (0) {{ (void)0; }}",
    "if (0x{a:x} == 0x{a:x} + 1) {{ (void)0; }}",
    "while (0) {{ (void)0; }}",
    "for (; 0x{a:x} < 0; ) {{ (void)0; }}",
    "if ({a} * {a} < 0) {{ (void)0; }}",
]


def op_deadcode(src, rng):
    toks = tokenize(src)
    sig = sig_indices(toks)
    body = find_body(toks)
    if body is None:
        return src
    kinds, inner = _block_kinds(toks, sig)
    cands = []
    paren = 0
    brace = 0
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind != "punct":
            continue
        if t.text == "(":
            paren += 1
        elif t.text == ")":
            paren -= 1
        elif t.text == "{":
            brace += 1
            if i == body[0]:
                cands.append(i)
        elif t.text == "}":
            brace -= 1
        elif t.text == ";" and i > body[0] and i < body[1] and paren == 0 and inner.get(i) == "STMT":
            nx = _next_sig(toks, sig, k)
            if nx is not None and nx.text in ("else", "while", ")", ";", ","):
                continue
            # skip ';' that terminates a declaration inside a switch before first case? harmless; keep.
            cands.append(i)
    if not cands:
        return src
    n_ins = max(1, min(4, len(cands) // 6))
    picks = sorted(rng.sample(cands, min(n_ins, len(cands))))
    out = []
    pset = set(picks)
    for i, t in enumerate(toks):
        out.append(t.text)
        if i in pset:
            tmpl = rng.choice(_DEAD)
            out.append(" " + tmpl.format(a=rng.randint(3, 4000)) + " ")
    return "".join(out)


# ---------------------------------------------------------------- O4 opaque predicates
def _match_paren(toks, sig, k):
    depth = 0
    for j in range(k, len(sig)):
        tx = toks[sig[j]].text
        if toks[sig[j]].kind != "punct":
            continue
        if tx == "(":
            depth += 1
        elif tx == ")":
            depth -= 1
            if depth == 0:
                return j
    return None


def op_opaque(src, rng):
    toks = tokenize(src)
    sig = sig_indices(toks)
    body = find_body(toks)
    if body is None:
        return src
    sites = []
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind == "ident" and t.text in ("if", "while") and body[0] < i < body[1]:
            nx = _next_sig(toks, sig, k)
            if nx is None or nx.text != "(":
                continue
            close = _match_paren(toks, sig, k + 1)
            if close is None:
                continue
            inner_idx = sig[k + 2:close]
            if not inner_idx:
                continue
            seg = toks[sig[k + 1]:sig[close] + 1]
            if any(x.kind == "pp" for x in seg) or any(x.text == ";" for x in seg):
                continue
            first, second = toks[inner_idx[0]], toks[inner_idx[1]] if len(inner_idx) > 1 else None
            if first.kind == "ident" and (first.text in ("const", "constexpr", "auto", "int", "unsigned", "long", "char",
                                                          "short", "float", "double", "struct", "bool", "signed", "static")):
                continue
            if first.kind == "ident" and second is not None and second.kind == "ident" and first.text not in _STMT_KW:
                continue
            sites.append((sig[k + 1], sig[close]))
    if not sites:
        return src
    chosen = [s for s in sites if rng.random() < 0.6] or [rng.choice(sites)]
    chosen = chosen[:8]
    insert_open, insert_close = {}, {}
    for (o, c) in chosen:
        n = rng.randint(3, 40)
        pred = f"((({n} * {n} + {n}) % 2) == 0)"
        insert_open[o] = "(("
        insert_close[c] = f") && {pred})"
    out = []
    for i, t in enumerate(toks):
        if i in insert_open:
            out.append("(" + "(")  # replace '(' with '((' so the condition becomes ((C) && P)
            continue
        if i in insert_close:
            out.append(insert_close[i])
            continue
        out.append(t.text)
    return "".join(out)


# ---------------------------------------------------------------- O5 single-state dispatcher
def op_flatten(src, rng):
    toks = tokenize(src)
    body = find_body(toks)
    if body is None:
        return src
    sig = sig_indices(toks)
    head = [toks[i] for i in sig if i < body[0]]
    if any(t.text == "try" for t in head):
        return src
    used = _all_idents(toks)
    while True:
        name = "_cf" + "".join(rng.choice("0123456789abcdef") for _ in range(4))
        if name not in used:
            break
    s, e = body
    inner = detokenize(toks[s + 1:e])
    new_body = ("{ int %(n)s = 0; for (;;) { switch (%(n)s) { case 0: {%(inner)s} %(n)s = 1; break; default: break; } "
                "if (%(n)s == 1) break; } }") % {"n": name, "inner": inner}
    return detokenize(toks[:s]) + new_body + detokenize(toks[e + 1:])


OP_FUNCS = {"rename": op_rename, "strenc": op_strenc, "deadcode": op_deadcode, "opaque": op_opaque,
            "flatten": op_flatten}


def apply_op(src: str, op: str, key: str, seed: int = 0) -> str:
    if op == "clean":
        return src
    if op == "allops":
        out = src
        for o in COMPOSE_ORDER:
            out = OP_FUNCS[o](out, make_rng(key, o, seed))
        return out
    return OP_FUNCS[op](src, make_rng(key, op, seed))


# ---------------------------------------------------------------- verification
def string_payload(src: str):
    """Concatenated decoded bytes of all plain string literals (order preserved); used for the strenc invariant."""
    out = []
    for t in tokenize(src):
        if t.kind == "string":
            d = unescape_c_string(t.text)
            out.append(d if d is not None else t.text.encode())
    return b"\x00|".join(out)


def check_preserved(orig: str, obf: str, op: str) -> dict:
    res = {"wellformed": True, "body_found": True, "string_payload_equal": True, "changed": obf != orig}
    tk = tokenize(obf)
    res["wellformed"] = is_wellformed(tk)
    res["body_found"] = find_body(tk) is not None
    res["string_payload_equal"] = string_payload(orig) == string_payload(obf)
    res["ok"] = res["wellformed"] and res["body_found"] and res["string_payload_equal"]
    return res


# ---------------------------------------------------------------- normalizers
_CONST_RE = re.compile(r"^[\d\s+\-*/%()<>=!&|xXa-fA-F~^]+$")


def _try_const(expr: str):
    e = expr.strip()
    if not e or not _CONST_RE.match(e) or not re.search(r"\d", e):
        return None
    if re.search(r"[A-Za-z_]", re.sub(r"0[xX][0-9a-fA-F]+", "", e)):
        return None
    py = e.replace("&&", " and ").replace("||", " or ")
    py = re.sub(r"!(?!=)", " not ", py)
    py = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", py)
    if "/" in py:
        py = py.replace("/", "//")
    try:
        v = eval(py, {"__builtins__": {}}, {})
        return int(bool(v)) if isinstance(v, bool) else int(v)
    except Exception:
        return None


def _split_top(expr: str, op: str):
    parts, depth, cur, i = [], 0, "", 0
    while i < len(expr):
        c = expr[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        if depth == 0 and expr.startswith(op, i):
            parts.append(cur)
            cur = ""
            i += len(op)
            continue
        cur += c
        i += 1
    parts.append(cur)
    return parts


def _strip_parens(e: str):
    e = e.strip()
    while e.startswith("(") and e.endswith(")"):
        d = 0
        ok = True
        for j, c in enumerate(e):
            d += c == "("
            d -= c == ")"
            if d == 0 and j < len(e) - 1:
                ok = False
                break
        if not ok:
            break
        e = e[1:-1].strip()
    return e


def _simplify_condition(cond: str):
    """Return (new_condition, const_value_or_None)."""
    c = _strip_parens(cond)
    v = _try_const(c)
    if v is not None:
        return str(1 if v else 0), (1 if v else 0)
    parts = _split_top(c, "&&")
    if len(parts) > 1:
        keep = []
        for p in parts:
            pv = _try_const(_strip_parens(p))
            if pv is None:
                keep.append(p.strip())
            elif pv == 0:
                return "0", 0
        if not keep:
            return "1", 1
        if len(keep) != len(parts):
            return " && ".join(keep) if len(keep) > 1 else keep[0], None
    return cond, None


def _fold_conditions_and_dead_blocks(src: str) -> str:
    toks = tokenize(src)
    sig = sig_indices(toks)
    kill_ranges = []
    repl = {}
    for k, i in enumerate(sig):
        t = toks[i]
        if t.kind != "ident" or t.text not in ("if", "while", "for"):
            continue
        nx = _next_sig(toks, sig, k)
        if nx is None or nx.text != "(":
            continue
        close = _match_paren(toks, sig, k + 1)
        if close is None:
            continue
        o, c = sig[k + 1], sig[close]
        text = detokenize(toks[o + 1:c])
        if t.text == "for":
            parts = text.split(";")
            if len(parts) != 3:
                continue
            cond, val = _simplify_condition(parts[1])
            if val == 0 and parts[0].strip() == "" and parts[2].strip() == "":
                after = sig[close + 1] if close + 1 < len(sig) else None
                if after is not None and toks[after].text == "{":
                    end = _match_brace(toks, sig, close + 1)
                    if end is not None:
                        kill_ranges.append((i, sig[end]))
            continue
        new, val = _simplify_condition(text)
        if val == 0:
            after = sig[close + 1] if close + 1 < len(sig) else None
            if after is not None and toks[after].text == "{":
                end = _match_brace(toks, sig, close + 1)
                if end is not None:
                    nxt = sig[end + 1] if end + 1 < len(sig) else None
                    if nxt is not None and toks[nxt].text == "else":
                        continue
                    kill_ranges.append((i, sig[end]))
                    continue
        if new != text:
            repl[o] = ("(" + new + ")", c)
    out = []
    skip_until = -1
    kill = sorted(kill_ranges)
    ki = 0
    i = 0
    while i < len(toks):
        while ki < len(kill) and kill[ki][1] < i:
            ki += 1
        if ki < len(kill) and kill[ki][0] <= i <= kill[ki][1]:
            i = kill[ki][1] + 1
            continue
        if i in repl:
            out.append(repl[i][0])
            i = repl[i][1] + 1
            continue
        out.append(toks[i].text)
        i += 1
    return "".join(out)


def _match_brace(toks, sig, k):
    depth = 0
    for j in range(k, len(sig)):
        tx = toks[sig[j]].text
        if toks[sig[j]].kind != "punct":
            continue
        if tx == "{":
            depth += 1
        elif tx == "}":
            depth -= 1
            if depth == 0:
                return j
    return None


def _strip_comments_ws(src: str) -> str:
    toks = tokenize(src)
    out = []
    for t in toks:
        if t.kind == "comment":
            out.append(" ")
        elif t.kind == "ws":
            out.append("\n" if "\n" in t.text else " ")
        else:
            out.append(t.text)
    text = "".join(out)
    return re.sub(r"[ \t]+", " ", text)


def _decode_printable_hex(src: str) -> str:
    toks = tokenize(src)
    for i, t in enumerate(toks):
        if t.kind != "string" or "\\x" not in t.text:
            continue
        data = unescape_c_string(t.text)
        if data is None:
            continue
        s = []
        for b in data:
            ch = chr(b)
            if 0x20 <= b <= 0x7E and ch not in '"\\?':
                s.append(ch)
            elif b == 10:
                s.append("\\n")
            elif b == 9:
                s.append("\\t")
            else:
                s.append("\\x%02x" % b)
        # an escape followed by a hex digit char would extend the escape; fall back if that could occur
        txt = "".join(s)
        if re.search(r"\\x[0-9a-f]{2}[0-9a-fA-F]", txt):
            continue
        toks[i] = Tok("string", '"' + txt + '"')
    return detokenize(toks)


def _canonicalize_locals(src: str) -> str:
    toks = tokenize(src)
    names, body = declared_names(toks)
    if not names:
        return src
    sig = sig_indices(toks)
    order = []
    for i in sig:
        if toks[i].kind == "ident" and toks[i].text in names and toks[i].text not in order:
            order.append(toks[i].text)
    used = _all_idents(toks)
    mapping = {}
    c = 1
    for n in order:
        while f"v{c}" in used:
            c += 1
        mapping[n] = f"v{c}"
        used.add(f"v{c}")
        c += 1
    return detokenize(_rename_tokens(toks, mapping))


_UNWRAP_RE = re.compile(
    r"\{\s*int\s+(_cf[0-9a-f]{4}|v\d+)\s*=\s*0\s*;\s*for\s*\(\s*;\s*;\s*\)\s*\{\s*switch\s*\(\s*\1\s*\)\s*\{\s*case\s+0\s*:\s*"
    r"\{(?P<inner>.*)\}\s*\1\s*=\s*1\s*;\s*break\s*;\s*default\s*:\s*break\s*;\s*\}\s*if\s*\(\s*\1\s*==\s*1\s*\)\s*break\s*;\s*\}\s*\}\s*$",
    re.S)


def _unwrap_dispatcher(src: str) -> str:
    toks = tokenize(src)
    body = find_body(toks)
    if body is None:
        return src
    s, e = body
    body_text = detokenize(toks[s:e + 1])
    m = _UNWRAP_RE.match(body_text)
    if not m:
        return src
    return detokenize(toks[:s]) + "{" + m.group("inner") + "}" + detokenize(toks[e + 1:])


def normalize(src: str, level: int) -> str:
    """level 1: comments/whitespace, folding of constant conditions, dead-block removal, printable hex string
    decoding, local identifier canonicalization. level 2: level 1 plus unwrapping of the single-state dispatcher
    (operator-aware upper bound)."""
    out = _strip_comments_ws(src)
    if level >= 2:
        out = _unwrap_dispatcher(out)
    out = _fold_conditions_and_dead_blocks(out)
    out = _decode_printable_hex(out)
    out = _canonicalize_locals(out)
    return out
