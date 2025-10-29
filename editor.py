import re
import pandas as pd
import streamlit as st

st.set_page_config(page_title="TS i18n Table Editor", layout="wide")
st.title("TS i18n Table Editor (ru / en / ar)")

# =============================================================
#  Hand-rolled tolerant TS object literal parser for i18n files
#  Supports:
#   - Keeps ALL prologue before `export default` (e.g., imports) and epilogue after the object
#   - export default { ... }
#   - nested objects
#   - keys: identifiers, quoted strings, or numbers (e.g., 1: 'январь')
#   - values: 'single', "double", or `backtick` strings (no ${} interpolation)
#   - trailing commas
#   - // and /* */ comments
#  Assumes translation values are strings.
# =============================================================

WHITESPACE = re.compile(r"\s+")
IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")  # kept for reference; we also support unicode idents below
NUM_RE = re.compile(r"-?(?:0|[1-9][0-9]*)")

class TSParseError(Exception):
    pass

class Cursor:
    def __init__(self, text: str):
        self.t = text
        self.i = 0
        self.n = len(text)
        self.line = 1
        self.col = 1
    def eof(self):
        return self.i >= self.n
    def peek(self, k=1):
        return self.t[self.i:self.i+k]
    def get(self):
        if self.eof():
            return ''
        ch = self.t[self.i]
        self.i += 1
        if ch == '\n':
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch
    def expect(self, s):
        if not self.t.startswith(s, self.i):
            raise TSParseError(f"Expected '{s}' at line {self.line}, col {self.col}")
        for _ in s:
            self.get()
    def skip_space_and_comments(self):
        while not self.eof():
            m = WHITESPACE.match(self.t, self.i)
            if m:
                chunk = m.group(0)
                self.i = m.end()
                lines = chunk.count('\n')
                if lines:
                    self.line += lines
                    self.col = 1 + len(chunk.split('\n')[-1])
                else:
                    self.col += len(chunk)
                continue
            if self.t.startswith('//', self.i):
                while not self.eof() and self.get() != '\n':
                    pass
                continue
            if self.t.startswith('/*', self.i):
                self.i += 2; self.col += 2
                while not self.eof() and not self.t.startswith('*/', self.i):
                    self.get()
                if self.eof():
                    raise TSParseError("Unterminated block comment")
                self.i += 2; self.col += 2
                continue
            break

# --------------- String readers ---------------

def read_string(cur: Cursor, quote: str) -> str:
    out = []
    cur.get()  # consume opening quote/backtick
    esc = False
    while not cur.eof():
        ch = cur.get()
        if quote == '`' and ch == '`' and not esc:
            break
        if quote in "'\"" and ch == quote and not esc:
            break
        if ch == '\\' and not esc:
            esc = True
            continue
        if esc:
            mapping = {'n': '\n', 'r': '\r', 't': '\t', '\\': '\\', '"': '"', "'": "'", '`': '`'}
            out.append(mapping.get(ch, ch))
            esc = False
        else:
            # keep ${...} literally; we don't evaluate template literals
            out.append(ch)
    return ''.join(out)

# --------------- Key & value parsers ---------------

def read_key(cur: Cursor):
    cur.skip_space_and_comments()
    if cur.eof():
        raise TSParseError("Unexpected EOF reading key")
    ch = cur.peek(1)
    # Computed property key: [IDENT or expression]
    if ch == '[':
        cur.get()  # consume '['
        cur.skip_space_and_comments()
        buf = []
        depth = 1
        in_str = None
        esc = False
        while not cur.eof():
            c = cur.get()
            if in_str:
                if esc:
                    esc = False
                elif c == '\\\\':
                    esc = True
                elif c == in_str:
                    in_str = None
                buf.append(c)
                continue
            if c in ('"', "'", '`'):
                in_str = c
                buf.append(c)
                continue
            if c == '[':
                depth += 1
                buf.append(c)
                continue
            if c == ']':
                depth -= 1
                if depth == 0:
                    break
                buf.append(c)
                continue
            buf.append(c)
        inner = ''.join(buf).strip()
        return f'[{inner}]'
    # Quoted key
    if ch in ('"', "'"):
        return read_string(cur, ch)
    # Unicode identifier key (first char is letter/_/$)
    first = cur.peek(1)
    if first and (first.isalpha() or first in ('_', '$')):
        # consume identifier: letters/digits/_/$ (unicode-aware)
        buf = []
        while not cur.eof():
            c = cur.peek(1)
            if c.isalnum() or c in ('_', '$'):
                buf.append(cur.get())
            else:
                break
        return ''.join(buf)
    # Numeric key
    m = NUM_RE.match(cur.t, cur.i)
    if m:
        cur.i = m.end(); cur.col += (m.end() - m.start())
        return m.group(0)
    raise TSParseError(f"Invalid object key at line {cur.line}, col {cur.col}")

def read_value(cur: Cursor):
    cur.skip_space_and_comments()
    if cur.eof():
        raise TSParseError("Unexpected EOF reading value")
    ch = cur.peek(1)
    # String (supports concatenation like 'a' + "b" + `c`)
    if ch in ('"', "'", '`'):
        val = read_string(cur, ch)
        while True:
            cur.skip_space_and_comments()
            if cur.peek(1) != '+':
                break
            cur.get()  # consume '+'
            cur.skip_space_and_comments()
            nxt = cur.peek(1)
            if nxt not in ('"', "'", '`'):
                raise TSParseError("Expected string after '+' in concatenation")
            val += read_string(cur, nxt)
        return val
    # Nested object
    if ch == '{':
        return read_object(cur)
    raise TSParseError(f"Only string/object values are supported (got '{ch}') at line {cur.line}, col {cur.col}")

# --------------- Object parser ---------------

def read_object(cur: Cursor):
    obj = {}
    cur.expect('{')
    while True:
        cur.skip_space_and_comments()
        if cur.peek(1) == '}':
            cur.get()
            break
        key = read_key(cur)
        cur.skip_space_and_comments()
        cur.expect(':')
        val = read_value(cur)
        obj[str(key)] = val
        cur.skip_space_and_comments()
        if cur.peek(1) == ',':
            cur.get()
            continue
        elif cur.peek(1) == '}':
            continue
        else:
            # tolerate stray whitespace/comments
            pass
    return obj

# --------------- High-level: extract export default (and keep prologue/epilogue) ---------------

def extract_export_default_parts(ts_code: str):
    m = re.search(r"export\s+default\s*{", ts_code)
    if not m:
        raise TSParseError("`export default {` not found")
    prologue = ts_code[:m.start()]
    start_brace = m.end() - 1
    depth = 0
    i = start_brace
    in_str = None
    esc = False
    while i < len(ts_code):
        ch = ts_code[i]
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'", '`'):
                in_str = ch
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    end_obj = i + 1
                    epilogue = ts_code[end_obj:]
                    return prologue, ts_code[start_brace:end_obj], epilogue
        i += 1
    raise TSParseError("Unbalanced braces for export default object")

# --------------- Flatten / Unflatten ---------------

def flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, path))
        else:
            out[path] = v if v is not None else ""
    return out

def unflatten(flat):
    root = {}
    for path, val in (flat or {}).items():
        cur = root
        parts = path.split('.')
        for i, p in enumerate(parts):
            if i == len(parts) - 1:
                cur[p] = val
            else:
                cur = cur.setdefault(p, {})
    return root

# --------------- Serialization back to TS ---------------

def bt_escape(s: str) -> str:
    return (
        str(s)
        .replace('\\', r'\\')
        .replace('`', r'\`')
        .replace('\n', r'\n')
        .replace('\r', r'\r')
        .replace('\t', r'\t')
    )

def _is_ident(s: str) -> bool:
    if not s:
        return False
    if not (s[0].isalpha() or s[0] in ('_', '$')):
        return False
    for ch in s[1:]:
        if not (ch.isalnum() or ch in ('_', '$')):
            return False
    return True

def render_obj(o: dict, indent: int = 2) -> str:
    pad = ' ' * indent
    lines = []
    for k, v in o.items():
        # Keep computed keys like [CONST] as-is
        if re.fullmatch(r"\[.*\]", k):
            key = k
        elif re.fullmatch(r"-?(?:0|[1-9][0-9]*)", k):
            key = k
        elif _is_ident(k):
            key = k
        else:
            safe_k = k.replace("\\", "\\\\").replace('"', '\\"')
            key = f'"{safe_k}"'
        if isinstance(v, dict):
            lines.append(f"{pad}{key}: {render_obj(v, indent + 2)}")
        else:
            lines.append(f"{pad}{key}: `{bt_escape(v if v is not None else '')}`")
    pad = ' ' * max(indent - 2, 0)
    return '{\n' + ',\n'.join(lines) + '\n' + pad + '}'


def serialize_export_default(by_lang: dict, prologue: str, epilogue: str) -> str:
    body = render_obj(by_lang, 2)
    # Keep original prologue (imports, comments) and epilogue (the trailing ;, comments, etc.)
    return f"{prologue}export default {body}{epilogue}"

# --------------- Streamlit UI ---------------
with st.sidebar:
    st.markdown("### Steps")
    st.markdown("1. Upload **messagesTranslate.ts**\n2. Edit translations\n3. Download updated .ts")

uploaded = st.file_uploader("Upload TypeScript translations file (.ts)", type=["ts", "tsx"])  # noqa: E501

if 'state' not in st.session_state:
    st.session_state.state = {
        'langs': ['ru', 'en', 'ar'],
        'prologue': '',
        'epilogue': '',
    }

if uploaded:
    ts_text = uploaded.read().decode('utf-8', errors='ignore')
    try:
        prologue, obj_text, epilogue = extract_export_default_parts(ts_text)
        cur = Cursor(obj_text)
        data = read_object(cur)
    except Exception as e:
        st.error(f"Parse failed: {e}")
        st.stop()

    st.session_state.state['prologue'] = prologue
    st.session_state.state['epilogue'] = epilogue

    langs = list(data.keys())
    st.session_state.state['langs'] = langs

    ru_flat = flatten(data.get('ru', {}))
    union = set(ru_flat.keys())
    for l in langs:
        union.update(flatten(data.get(l, {})).keys())
    keys_sorted = sorted(union)

    rows = []
    per_lang_flat = {l: flatten(data.get(l, {})) for l in langs}
    for k in keys_sorted:
        row = {'key': k}
        for l in langs:
            row[l] = per_lang_flat[l].get(k, "")
        rows.append(row)
    df = pd.DataFrame(rows)

    st.write("### Edit translations")
    edited = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={"key": st.column_config.TextColumn("Key", width=420, disabled=True)},
    )

    by_lang_flat = {l: {} for l in langs}
    for _, r in edited.iterrows():
        k = r['key']
        for l in langs:
            by_lang_flat[l][k] = r.get(l, "")
    by_lang_nested = {l: unflatten(by_lang_flat[l]) for l in langs}

    ts_out = serialize_export_default(by_lang_nested, st.session_state.state['prologue'], st.session_state.state['epilogue'])
    st.download_button(
        label="Download updated .ts",
        data=ts_out.encode('utf-8'),
        file_name="messagesTranslate.updated.ts",
        mime="text/typescript",
    )

    with st.expander("Preview output (readonly)"):
        st.code(ts_out, language="typescript")
else:
    st.info("Upload your TypeScript file to begin.")

st.caption("Parser keeps original imports/prologue and epilogue, supports identifiers, numeric keys, and string values (' / \" / `). Template literals are saved literally (no ${} evaluation).")
