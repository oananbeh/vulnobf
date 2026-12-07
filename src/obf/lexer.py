"""Minimal C/C++ lexer. Tokens concatenate back to the exact source text."""
import re
from dataclasses import dataclass

KEYWORDS = set("""auto break case char const continue default do double else enum extern float for goto if inline
int long register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while
_Bool _Complex bool class namespace template typename this new delete throw try catch public private protected
virtual operator nullptr true false constexpr noexcept override final explicit friend mutable using static_assert
alignof decltype typeid co_return co_await co_yield asm __asm__ __attribute__ defined NULL""".split())

_TOKEN_RE = re.compile(r"""
  (?P<ws>[ \t\r\f\v\n]+)
 |(?P<comment>//[^\n]*|/\*.*?\*/)
 |(?P<string>"(?:\\.|[^"\\\n])*")
 |(?P<char>'(?:\\.|[^'\\\n])*')
 |(?P<number>0[xX][0-9a-fA-F']+[uUlL]*|\d[\d']*(?:\.\d*)?(?:[eE][+-]?\d+)?[uUlLfF]*|\.\d+(?:[eE][+-]?\d+)?[fF]?)
 |(?P<ident>[A-Za-z_][A-Za-z_0-9]*)
 |(?P<punct><<=|>>=|\.\.\.|->\*|<=>|->|::|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|\#\#|.)
""", re.X | re.S)


@dataclass
class Tok:
    kind: str   # ws comment pp string char number ident punct
    text: str


def tokenize(src: str):
    """Return list of Tok. Preprocessor lines (with backslash continuations) become one 'pp' token."""
    toks = []
    i, n = 0, len(src)
    at_line_start = True
    while i < n:
        if at_line_start:
            j = i
            while j < n and src[j] in " \t":
                j += 1
            if j < n and src[j] == "#":
                k = j
                while k < n:
                    nl = src.find("\n", k)
                    if nl == -1:
                        k = n
                        break
                    if src[nl - 1] == "\\" or (nl >= 2 and src[nl - 1] == "\r" and src[nl - 2] == "\\"):
                        k = nl + 1
                        continue
                    k = nl
                    break
                if j > i:
                    toks.append(Tok("ws", src[i:j]))
                toks.append(Tok("pp", src[j:k]))
                i = k
                at_line_start = False
                continue
        m = _TOKEN_RE.match(src, i)
        if not m:  # should not happen: '.' matches anything except newline handled by ws
            toks.append(Tok("punct", src[i]))
            i += 1
            continue
        kind = m.lastgroup
        text = m.group()
        toks.append(Tok(kind, text))
        i = m.end()
        at_line_start = kind == "ws" and text.endswith("\n") or (at_line_start and kind == "ws")
        if kind != "ws":
            at_line_start = False
        elif "\n" in text:
            at_line_start = True
    assert "".join(t.text for t in toks) == src, "lexer must be lossless"
    return toks


def detokenize(toks):
    return "".join(t.text for t in toks)


def sig_indices(toks):
    """Indices of significant tokens (not ws/comment/pp)."""
    return [i for i, t in enumerate(toks) if t.kind not in ("ws", "comment", "pp")]


def is_wellformed(toks) -> bool:
    stack = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for t in toks:
        if t.kind != "punct":
            continue
        if t.text in "([{":
            stack.append(t.text)
        elif t.text in pairs:
            if not stack or stack.pop() != pairs[t.text]:
                return False
    return not stack


def find_body(toks):
    """(start, end) token indices of the function body braces: the first depth-0 '{' whose match is the last
    significant token. Returns None if not found."""
    sig = sig_indices(toks)
    if not sig:
        return None
    last = sig[-1]
    if toks[last].text != "}":
        return None
    depth = 0
    match = {}
    stack = []
    for i in sig:
        t = toks[i]
        if t.kind != "punct":
            continue
        if t.text == "{":
            stack.append(i)
        elif t.text == "}":
            if not stack:
                return None
            match[stack.pop()] = i
    for s, e in sorted(match.items()):
        if e == last:
            return s, e
    return None
