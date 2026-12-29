"""Clean-room parsers & data structures families for TS-R2 (8 train x 24 + 2 val x 18 = 228 tasks).

Train families (8):
  1. parse_csv_tsv
  2. parse_ini_dotenv
  3. parse_semver_version
  4. parse_cron_duration
  5. parse_glob_pattern
  6. ds_lru_cache
  7. ds_interval_ops
  8. ds_diff_lcs

Val families (2, strictly held-out):
  9. val_ds_topo_graph
 10. val_ds_trie_index
"""

from __future__ import annotations

from ts_v4_lib import TsSpec


def _spec(
    task_id: str,
    family: str,
    split: str,
    difficulty: str,
    description: str,
    api_signature: str,
    code: str,
    test_code: str,
    prompt_variant: int,
) -> TsSpec:
    return TsSpec(
        task_id=task_id,
        family=family,
        category="parsers_and_ds",
        split=split,
        mode="greenfield",
        difficulty=difficulty,
        description=description,
        api_signature=api_signature,
        reference_files={"src/solution.ts": code.strip() + "\n"},
        test_code=test_code.strip() + "\n",
        prompt_variant=prompt_variant,
    )


def _build_csv_tsv() -> list[TsSpec]:
    fam = "parse_csv_tsv"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: RFC-4180 CSV parser supporting quoted fields, escaped `""`, and embedded newlines (4 variants)
    for t_name, fn_name, delim in [
        ("CsvMatrix", "parseCsvRows", ","),
        ("SemicolonGrid", "parseSemicolonCsv", ";"),
        ("PipeTable", "parsePipeDelimited", "|"),
        ("TsvMatrix", "parseTabDelimited", "\\t"),
    ]:
        d_lit = delim
        d_char = "\t" if delim == "\\t" else delim
        api = f"export type {t_name} = string[][];\nexport function {fn_name}(input: string): {t_name};"
        code = f"""
export type {t_name} = string[][];

export function {fn_name}(input: string): {t_name} {{
  if (input.length === 0) return [];
  const delim = "{d_lit}";
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < input.length; i++) {{
    const ch = input[i] as string;
    if (inQuotes) {{
      if (ch === '"') {{
        if (input[i + 1] === '"') {{
          field += '"';
          i++;
        }} else {{
          inQuotes = false;
        }}
      }} else {{
        field += ch;
      }}
    }} else if (ch === '"') {{
      inQuotes = true;
    }} else if (ch === delim) {{
      row.push(field);
      field = "";
    }} else if (ch === "\\r") {{
      if (input[i + 1] === "\\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    }} else if (ch === "\\n") {{
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    }} else {{
      field += ch;
    }}
  }}
  row.push(field);
  rows.push(row);
  return rows;
}}
"""
        sample_js = f'a{d_lit}"b{d_lit}c"{d_lit}"d""e"\\n1{d_lit}"line1\\nline2"{d_lit}3'
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const rows = {fn_name}('{sample_js}');
assertEq(rows, [["a", "b{d_lit}c", 'd"e'], ["1", "line1\\nline2", "3"]]);
assertEq({fn_name}(""), []);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement RFC-4180 parser `{fn_name}` with delimiter `{d_char!r}`, handling quoted fields, doubled quotes `\"\"`, CRLF/LF, and embedded newlines.", api, code, test, idx))
        idx += 1

    # Archetype 2: CSV-with-headers parser returning Record<string, string>[] (4 variants)
    for t_name, fn_name in [
        ("CsvRecord", "parseCsvObjects"),
        ("TableRowObj", "decodeCsvWithHeaders"),
        ("NamedCsvRow", "csvToRecords"),
        ("HeaderRow", "parseHeaderCsv"),
    ]:
        api = f"export type {t_name} = Record<string, string>;\nexport function {fn_name}(input: string): {t_name}[];"
        code = f"""
export type {t_name} = Record<string, string>;

function splitLine(line: string): string[] {{
  const out: string[] = [];
  let cur = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {{
    const ch = line[i] as string;
    if (quoted) {{
      if (ch === '"' && line[i + 1] === '"') {{ cur += '"'; i++; }}
      else if (ch === '"') quoted = false;
      else cur += ch;
    }} else if (ch === '"') quoted = true;
    else if (ch === ",") {{ out.push(cur); cur = ""; }}
    else cur += ch;
  }}
  out.push(cur);
  return out;
}}

export function {fn_name}(input: string): {t_name}[] {{
  const lines = input.replace(/\\r\\n/g, "\\n").split("\\n").filter((l) => l.length > 0);
  const headerLine = lines[0];
  if (headerLine === undefined) return [];
  const headers = splitLine(headerLine);
  const out: {t_name}[] = [];
  for (let r = 1; r < lines.length; r++) {{
    const cols = splitLine(lines[r] ?? "");
    const rec: Record<string, string> = {{}};
    for (let c = 0; c < headers.length; c++) {{
      const h = headers[c];
      if (h !== undefined) rec[h] = cols[c] ?? "";
    }}
    out.push(rec);
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const objs = {fn_name}('id,name,note\\n1,"Ada, L.","hi"\\n2,Bob');
assertEq(objs, [{{ id: "1", name: "Ada, L.", note: "hi" }}, {{ id: "2", name: "Bob", note: "" }}]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement header-keyed CSV parser `{fn_name}` defaulting missing trailing cells to `''`.", api, code, test, idx))
        idx += 1

    # Archetype 3: RFC-4180 CSV serializer quoting only when needed (4 variants)
    for t_name, fn_name, delim in [
        ("CsvOutput", "stringifyCsvRows", ","),
        ("SemiOutput", "encodeSemicolonRows", ";"),
        ("TabOutput", "encodeTsvRows", "\\t"),
        ("PipeOutput", "encodePipeRows", "|"),
    ]:
        api = f"export type {t_name} = string;\nexport function {fn_name}(rows: readonly (readonly string[])[]): {t_name};"
        code = f"""
export type {t_name} = string;

export function {fn_name}(rows: readonly (readonly string[])[]): {t_name} {{
  const delim = "{delim}";
  const escapeCell = (cell: string): string => {{
    if (cell.includes(delim) || cell.includes('"') || cell.includes("\\n") || cell.includes("\\r")) {{
      return '"' + cell.replace(/"/g, '""') + '"';
    }}
    return cell;
  }};
  return rows.map((row) => row.map(escapeCell).join(delim)).join("\\n");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([["plain", 'a"b', "x{delim}y"]]), 'plain{delim}"a""b"{delim}"x{delim}y"');
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement RFC-4180 serializer `{fn_name}` quoting fields containing delimiter, quotes, or newlines.", api, code, test, idx))
        idx += 1

    # Archetype 4: CSV column projector & filter (4 variants)
    for t_name, fn_name in [
        ("ProjectedCsv", "projectCsvColumns"),
        ("ColumnSlice", "selectCsvFields"),
        ("TrimmedTable", "extractCsvCols"),
        ("CsvSubset", "sliceCsvColumns"),
    ]:
        api = f"export interface {t_name} {{ readonly headers: string[]; readonly rows: string[][]; }}\nexport function {fn_name}(csv: string, wantedCols: readonly string[]): {t_name};"
        code = f"""
export interface {t_name} {{
  readonly headers: string[];
  readonly rows: string[][];
}}

export function {fn_name}(csv: string, wantedCols: readonly string[]): {t_name} {{
  const lines = csv.replace(/\\r\\n/g, "\\n").split("\\n").filter((l) => l.length > 0);
  const first = lines[0];
  if (first === undefined) return {{ headers: [], rows: [] }};
  const allHeaders = first.split(",");
  const indices: number[] = [];
  const headers: string[] = [];
  for (const col of wantedCols) {{
    const idx = allHeaders.indexOf(col);
    if (idx >= 0) {{
      indices.push(idx);
      headers.push(col);
    }}
  }}
  const rows: string[][] = [];
  for (let i = 1; i < lines.length; i++) {{
    const cells = (lines[i] ?? "").split(",");
    rows.push(indices.map((idx) => cells[idx] ?? ""));
  }}
  return {{ headers, rows }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("a,b,c\\n1,2,3\\n4,5,6", ["c", "a", "missing"]), {{ headers: ["c", "a"], rows: [["3", "1"], ["6", "4"]] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement CSV column projector `{fn_name}` preserving requested column order and skipping unknown columns.", api, code, test, idx))
        idx += 1

    # Archetype 5: CSV typed numeric column aggregator (4 variants)
    for t_name, fn_name in [
        ("ColumnSummary", "summarizeNumericCol"),
        ("CsvColStats", "computeCsvColStats"),
        ("FieldMetrics", "aggregateCsvColumn"),
        ("NumericStats", "statsForCsvCol"),
    ]:
        api = f"export interface {t_name} {{ readonly count: number; readonly sum: number; readonly min: number; readonly max: number; }}\nexport function {fn_name}(csv: string, colName: string): {t_name} | null;"
        code = f"""
export interface {t_name} {{
  readonly count: number;
  readonly sum: number;
  readonly min: number;
  readonly max: number;
}}

export function {fn_name}(csv: string, colName: string): {t_name} | null {{
  const lines = csv.replace(/\\r\\n/g, "\\n").split("\\n").filter((l) => l.trim().length > 0);
  const hdr = lines[0];
  if (hdr === undefined) return null;
  const colIdx = hdr.split(",").map((s) => s.trim()).indexOf(colName);
  if (colIdx < 0) return null;
  let count = 0, sum = 0, min = Infinity, max = -Infinity;
  for (let i = 1; i < lines.length; i++) {{
    const raw = (lines[i] ?? "").split(",")[colIdx]?.trim();
    if (raw === undefined || raw === "") continue;
    const n = Number(raw);
    if (!Number.isFinite(n)) continue;
    count++;
    sum += n;
    if (n < min) min = n;
    if (n > max) max = n;
  }}
  return count === 0 ? null : {{ count, sum, min, max }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("id,ms\\n1,10\\n2,bad\\n3,30\\n4,20", "ms"), {{ count: 3, sum: 60, min: 10, max: 30 }});
assertEq({fn_name}("id,ms\\n1,bad", "ms"), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` summarizing finite numeric values in a named CSV column.", api, code, test, idx))
        idx += 1

    # Archetype 6: CSV row validator with malformed-quote error reporting (4 variants)
    for res_t, fn_name in [
        ("CsvParseResult", "parseCsvStrict"),
        ("CheckedCsv", "decodeCsvChecked"),
        ("SafeCsvOut", "parseStrictCsvLine"),
        ("ValidatedCsv", "readStrictCsvLine"),
    ]:
        api = f"export type {res_t} = {{ readonly ok: true; readonly fields: string[] }} | {{ readonly ok: false; readonly error: string }};\nexport function {fn_name}(line: string): {res_t};"
        code = f"""
export type {res_t} =
  | {{ readonly ok: true; readonly fields: string[] }}
  | {{ readonly ok: false; readonly error: string }};

export function {fn_name}(line: string): {res_t} {{
  const fields: string[] = [];
  let i = 0;
  while (i <= line.length) {{
    if (line[i] === '"') {{
      i++;
      let val = "";
      let closed = false;
      while (i < line.length) {{
        const ch = line[i] as string;
        if (ch === '"') {{
          if (line[i + 1] === '"') {{
            val += '"';
            i += 2;
          }} else {{
            closed = true;
            i++;
            break;
          }}
        }} else {{
          val += ch;
          i++;
        }}
      }}
      if (!closed) return {{ ok: false, error: "unterminated_quote" }};
      if (i < line.length && line[i] !== ",") return {{ ok: false, error: "unexpected_char_after_quote" }};
      fields.push(val);
      if (i === line.length) break;
      i++;
    }} else {{
      let val = "";
      while (i < line.length && line[i] !== ",") {{
        if (line[i] === '"') return {{ ok: false, error: "bare_quote_in_field" }};
        val += line[i] as string;
        i++;
      }}
      fields.push(val);
      if (i === line.length) break;
      i++;
    }}
  }}
  return {{ ok: true, fields }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}('a,"b,c","d""e",'), {{ ok: true, fields: ["a", "b,c", 'd"e', ""] }});
assertEq({fn_name}('"unclosed'), {{ ok: false, error: "unterminated_quote" }});
assertEq({fn_name}('a"b,c'), {{ ok: false, error: "bare_quote_in_field" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement strict RFC-4180 single-line parser `{fn_name}` detecting unterminated quotes, bare quotes, and trailing garbage after closing quotes.", api, code, test, idx))
        idx += 1

    return out


def _build_ini_dotenv() -> list[TsSpec]:
    fam = "parse_ini_dotenv"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Sectioned INI parser with comments `;` / `#` (4 variants)
    for t_name, fn_name in [
        ("IniDoc", "parseIniText"),
        ("IniSections", "decodeIniConfig"),
        ("SectionedCfg", "readIniDocument"),
        ("IniTree", "parseSectionedIni"),
    ]:
        api = f"export type {t_name} = Record<string, Record<string, string>>;\nexport function {fn_name}(input: string): {t_name};"
        code = f"""
export type {t_name} = Record<string, Record<string, string>>;

export function {fn_name}(input: string): {t_name} {{
  const doc: {t_name} = {{}};
  let section = "default";
  for (const rawLine of input.replace(/\\r\\n/g, "\\n").split("\\n")) {{
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || line.startsWith(";")) continue;
    if (line.startsWith("[") && line.endsWith("]")) {{
      section = line.slice(1, -1).trim();
      if (!doc[section]) doc[section] = {{}};
      continue;
    }}
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    const val = line.slice(eq + 1).trim();
    let secObj = doc[section];
    if (!secObj) {{
      secObj = {{}};
      doc[section] = secObj;
    }}
    secObj[key] = val;
  }}
  return doc;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const parsed = {fn_name}("; comment\\nmode = prod\\n[db]\\nhost = 127.0.0.1\\nport = 5432\\n# ignore\\n");
assertEq(parsed, {{ default: {{ mode: "prod" }}, db: {{ host: "127.0.0.1", port: "5432" }} }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement sectioned INI parser `{fn_name}` placing top-level keys under `'default'` and skipping `#`/`;` comments.", api, code, test, idx))
        idx += 1

    # Archetype 2: Dotenv parser supporting `export `, single/double quotes, escapes, inline comments (4 variants)
    for t_name, fn_name in [
        ("EnvVars", "parseDotenvText"),
        ("DotenvMap", "decodeDotenv"),
        ("EnvRecord", "loadDotenvString"),
        ("ParsedEnv", "parseEnvFile"),
    ]:
        api = f"export type {t_name} = Record<string, string>;\nexport function {fn_name}(input: string): {t_name};"
        code = f"""
export type {t_name} = Record<string, string>;

export function {fn_name}(input: string): {t_name} {{
  const out: {t_name} = {{}};
  for (const rawLine of input.replace(/\\r\\n/g, "\\n").split("\\n")) {{
    let line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    if (line.startsWith("export ")) line = line.slice(7).trim();
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let rawVal = line.slice(eq + 1).trim();
    if (rawVal.startsWith('"') && rawVal.endsWith('"') && rawVal.length >= 2) {{
      rawVal = rawVal.slice(1, -1).replace(/\\\\n/g, "\\n").replace(/\\\\"/g, '"');
    }} else if (rawVal.startsWith("'") && rawVal.endsWith("'") && rawVal.length >= 2) {{
      rawVal = rawVal.slice(1, -1);
    }} else {{
      const hash = rawVal.indexOf(" #");
      if (hash >= 0) rawVal = rawVal.slice(0, hash).trim();
    }}
    out[key] = rawVal;
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const env = {fn_name}('# hdr\\nexport PORT=8080 # port\\nMSG="hi\\\\nworld"\\nRAW=\\'a\\\\nb\\'\\n');
assertEq(env, {{ PORT: "8080", MSG: "hi\\nworld", RAW: "a\\\\nb" }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `.env` parser `{fn_name}` handling `export `, quoted escapes, literal single quotes, and inline `#` comments.", api, code, test, idx))
        idx += 1

    # Archetype 3: Dotted-key flat config to nested object expander (4 variants)
    for t_name, fn_name in [
        ("NestedConfig", "expandDottedConfig"),
        ("ConfigTree", "unflattenDotKeys"),
        ("HierConfig", "nestDottedEntries"),
        ("TreeRecord", "buildNestedConfig"),
    ]:
        api = f"export type {t_name} = {{ [key: string]: string | {t_name} }};\nexport function {fn_name}(entries: Readonly<Record<string, string>>): {t_name};"
        code = f"""
export type {t_name} = {{ [key: string]: string | {t_name} }};

export function {fn_name}(entries: Readonly<Record<string, string>>): {t_name} {{
  const root: {t_name} = {{}};
  for (const [flatKey, val] of Object.entries(entries)) {{
    const parts = flatKey.split(".").filter((p) => p.length > 0);
    if (parts.length === 0) continue;
    let cur: {t_name} = root;
    for (let i = 0; i < parts.length - 1; i++) {{
      const seg = parts[i] as string;
      const existing = cur[seg];
      if (existing === undefined || typeof existing === "string") {{
        const next: {t_name} = {{}};
        cur[seg] = next;
        cur = next;
      }} else {{
        cur = existing;
      }}
    }}
    const leaf = parts[parts.length - 1] as string;
    cur[leaf] = val;
  }}
  return root;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ "db.primary.host": "h1", "db.primary.port": "5432", "app.name": "k" }}), {{
  db: {{ primary: {{ host: "h1", port: "5432" }} }},
  app: {{ name: "k" }},
}});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement dotted-key expander `{fn_name}` producing recursive `{t_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Typed INI scalar value decoder (boolean | number | string | string[]) (4 variants)
    for v_t, fn_name in [
        ("IniScalar", "decodeIniValue"),
        ("TypedCfgVal", "parseConfigScalar"),
        ("ConfigAtom", "inferIniScalar"),
        ("DecodedSetting", "coerceSettingVal"),
    ]:
        api = f"export type {v_t} = boolean | number | string | string[];\nexport function {fn_name}(raw: string): {v_t};"
        code = f"""
export type {v_t} = boolean | number | string | string[];

export function {fn_name}(raw: string): {v_t} {{
  const s = raw.trim();
  if (s === "true") return true;
  if (s === "false") return false;
  if (s.startsWith("[") && s.endsWith("]")) {{
    const inner = s.slice(1, -1).trim();
    if (!inner) return [];
    return inner.split(",").map((x) => x.trim());
  }}
  if (/^-?\\d+(?:\\.\\d+)?$/.test(s)) return Number(s);
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {{
    return s.slice(1, -1);
  }}
  return s;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("true"), true);
assertEq({fn_name}("-42.5"), -42.5);
assertEq({fn_name}("[a, b, c]"), ["a", "b", "c"]);
assertEq({fn_name}('"123"'), "123");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement typed config scalar decoder `{fn_name}` handling booleans, bracket lists, numbers, and quoted strings.", api, code, test, idx))
        idx += 1

    # Archetype 5: Deterministic INI serializer (sorted sections & keys) (4 variants)
    for t_name, fn_name in [
        ("IniInput", "serializeIniSorted"),
        ("ConfigMap", "formatIniDocument"),
        ("SectionMap", "renderSortedIni"),
        ("IniTable", "emitIniText"),
    ]:
        api = f"export type {t_name} = Readonly<Record<string, Readonly<Record<string, string>>>>;\nexport function {fn_name}(doc: {t_name}): string;"
        code = f"""
export type {t_name} = Readonly<Record<string, Readonly<Record<string, string>>>>;

export function {fn_name}(doc: {t_name}): string {{
  const sections = Object.keys(doc).sort();
  const blocks: string[] = [];
  for (const sec of sections) {{
    const table = doc[sec];
    if (!table) continue;
    const lines = [`[${{sec}}]`];
    for (const key of Object.keys(table).sort()) {{
      const val = table[key];
      if (val !== undefined) lines.push(`${{key}} = ${{val}}`);
    }}
    blocks.push(lines.join("\\n"));
  }}
  return blocks.join("\\n\\n");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ z: {{ b: "2", a: "1" }}, a: {{ k: "v" }} }}), "[a]\\nk = v\\n\\n[z]\\na = 1\\nb = 2");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement deterministic sorted INI serializer `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Dotenv variable interpolation (`${VAR}` / `${VAR:-default}`) (4 variants)
    for fn_name in ["expandEnvRefs", "interpolateEnvMap", "resolveEnvVars", "substituteEnvRefs"]:
        api = f"export function {fn_name}(input: string, vars: Readonly<Record<string, string>>): string;"
        code = f"""
export function {fn_name}(input: string, vars: Readonly<Record<string, string>>): string {{
  return input.replace(/\\$\\{{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}}]*))?\\}}/g, (_m, name: string, defVal?: string) => {{
    if (Object.hasOwn(vars, name)) {{
      const val = vars[name];
      if (val !== undefined && val !== "") return val;
    }}
    return defVal ?? "";
  }});
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("http://${{HOST:-localhost}}:${{PORT:-80}}/v1", {{ HOST: "api", PORT: "" }}), "http://api:80/v1");
assertEq({fn_name}("${{MISSING}}", {{}}), "");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement shell-style `${{VAR}}` and `${{VAR:-default}}` interpolator `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_semver_version() -> list[TsSpec]:
    fam = "parse_semver_version"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Strict SemVer 2.0 parser (rejecting leading zeros on numeric parts) (4 variants)
    for sv_t, fn_name in [
        ("SemverParts", "parseSemverStrict"),
        ("VersionInfo", "decodeSemver"),
        ("ParsedSemver", "parseVersion2"),
        ("SemverObj", "readSemver2"),
    ]:
        api = f"export interface {sv_t} {{ readonly major: number; readonly minor: number; readonly patch: number; readonly prerelease: string[]; readonly build: string[]; }}\nexport function {fn_name}(raw: string): {sv_t} | null;"
        code = f"""
export interface {sv_t} {{
  readonly major: number;
  readonly minor: number;
  readonly patch: number;
  readonly prerelease: string[];
  readonly build: string[];
}}

const SEMVER_RE = /^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-((?:0|[1-9]\\d*|\\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\\.(?:0|[1-9]\\d*|\\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?(?:\\+([0-9a-zA-Z-]+(?:\\.[0-9a-zA-Z-]+)*))?$/;

export function {fn_name}(raw: string): {sv_t} | null {{
  const m = raw.match(SEMVER_RE);
  if (!m) return null;
  const maj = m[1], min = m[2], pat = m[3];
  if (maj === undefined || min === undefined || pat === undefined) return null;
  return {{
    major: Number(maj),
    minor: Number(min),
    patch: Number(pat),
    prerelease: m[4] ? m[4].split(".") : [],
    build: m[5] ? m[5].split(".") : [],
  }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("1.2.3-alpha.1+build.42"), {{ major: 1, minor: 2, patch: 3, prerelease: ["alpha", "1"], build: ["build", "42"] }});
assertEq({fn_name}("01.2.3"), null);
assertEq({fn_name}("1.2.3-01"), null);
assertEq({fn_name}("0.0.0"), {{ major: 0, minor: 0, patch: 0, prerelease: [], build: [] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement strict SemVer 2.0 parser `{fn_name}` rejecting leading zeros in numeric identifiers.", api, code, test, idx))
        idx += 1

    # Archetype 2: SemVer 2.0 precedence comparator (including prerelease rules & ignoring build metadata) (4 variants)
    for fn_name in ["compareSemver", "cmpSemver2", "semverPrecedence", "orderSemverPair"]:
        api = f"export function {fn_name}(a: string, b: string): -1 | 0 | 1;"
        code = f"""
interface Parts {{ major: number; minor: number; patch: number; pre: string[]; }}

function parse(s: string): Parts {{
  const noBuild = s.split("+")[0] ?? s;
  const dash = noBuild.indexOf("-");
  const core = dash >= 0 ? noBuild.slice(0, dash) : noBuild;
  const preStr = dash >= 0 ? noBuild.slice(dash + 1) : "";
  const nums = core.split(".").map(Number);
  return {{
    major: nums[0] ?? 0,
    minor: nums[1] ?? 0,
    patch: nums[2] ?? 0,
    pre: preStr ? preStr.split(".") : [],
  }};
}}

export function {fn_name}(a: string, b: string): -1 | 0 | 1 {{
  const pa = parse(a);
  const pb = parse(b);
  for (const [x, y] of [[pa.major, pb.major], [pa.minor, pb.minor], [pa.patch, pb.patch]] as const) {{
    if (x !== y) return x < y ? -1 : 1;
  }}
  if (pa.pre.length === 0 && pb.pre.length === 0) return 0;
  if (pa.pre.length === 0) return 1;
  if (pb.pre.length === 0) return -1;
  const n = Math.min(pa.pre.length, pb.pre.length);
  for (let i = 0; i < n; i++) {{
    const ia = pa.pre[i] as string;
    const ib = pb.pre[i] as string;
    if (ia === ib) continue;
    const na = /^\\d+$/.test(ia);
    const nb = /^\\d+$/.test(ib);
    if (na && nb) return Number(ia) < Number(ib) ? -1 : 1;
    if (na !== nb) return na ? -1 : 1;
    return ia < ib ? -1 : 1;
  }}
  if (pa.pre.length === pb.pre.length) return 0;
  return pa.pre.length < pb.pre.length ? -1 : 1;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("1.0.0-alpha.1", "1.0.0-alpha.beta"), -1);
assertEq({fn_name}("1.0.0-alpha.2", "1.0.0-alpha.10"), -1);
assertEq({fn_name}("1.0.0-rc.1", "1.0.0"), -1);
assertEq({fn_name}("1.0.0+a", "1.0.0+b"), 0);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement SemVer 2.0 precedence comparator `{fn_name}` following numeric-vs-lexical prerelease rules and ignoring `+build`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Caret `^` and Tilde `~` SemVer range matcher (4 variants)
    for fn_name in ["matchesCaretTilde", "satisfiesSimpleRange", "checkSemverRange", "inCaretOrTilde"]:
        api = f"export function {fn_name}(version: string, range: string): boolean;"
        code = f"""
function toTuple(v: string): readonly [number, number, number] | null {{
  const m = v.trim().match(/^(\\d+)\\.(\\d+)\\.(\\d+)$/);
  if (!m) return null;
  return [Number(m[1]), Number(m[2]), Number(m[3])] as const;
}}

function cmp(a: readonly [number, number, number], b: readonly [number, number, number]): number {{
  return a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
}}

export function {fn_name}(version: string, range: string): boolean {{
  const v = toTuple(version);
  if (!v) return false;
  const r = range.trim();
  if (r.startsWith("^")) {{
    const base = toTuple(r.slice(1));
    if (!base) return false;
    const upper: readonly [number, number, number] =
      base[0] > 0 ? [base[0] + 1, 0, 0] : base[1] > 0 ? [0, base[1] + 1, 0] : [0, 0, base[2] + 1];
    return cmp(v, base) >= 0 && cmp(v, upper) < 0;
  }}
  if (r.startsWith("~")) {{
    const base = toTuple(r.slice(1));
    if (!base) return false;
    const upper: readonly [number, number, number] = [base[0], base[1] + 1, 0];
    return cmp(v, base) >= 0 && cmp(v, upper) < 0;
  }}
  const exact = toTuple(r);
  return exact !== null && cmp(v, exact) === 0;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("1.4.0", "^1.2.3"));
assert(!{fn_name}("2.0.0", "^1.2.3"));
assert({fn_name}("0.2.9", "^0.2.3"));
assert(!{fn_name}("0.3.0", "^0.2.3"));
assert({fn_name}("1.2.9", "~1.2.3"));
assert(!{fn_name}("1.3.0", "~1.2.3"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}` evaluating exact, `^`, and `~` SemVer ranges including `0.x` caret rules.", api, code, test, idx))
        idx += 1

    # Archetype 4: Space-separated comparator set matcher (`>=1.2.0 <2.0.0`) (4 variants)
    for fn_name in ["matchesComparatorSet", "satisfiesComparators", "evalSemverBounds", "checkVersionBounds"]:
        api = f"export function {fn_name}(version: string, spec: string): boolean;"
        code = f"""
function parseCore(s: string): readonly [number, number, number] | null {{
  const m = s.match(/^(\\d+)\\.(\\d+)\\.(\\d+)$/);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] as const : null;
}}

function cmp(a: readonly [number, number, number], b: readonly [number, number, number]): number {{
  return a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
}}

export function {fn_name}(version: string, spec: string): boolean {{
  const v = parseCore(version.trim());
  if (!v) return false;
  const parts = spec.trim().split(/\\s+/).filter((p) => p.length > 0);
  if (parts.length === 0) return false;
  for (const part of parts) {{
    const m = part.match(/^(>=|<=|>|<|=)?(\\d+\\.\\d+\\.\\d+)$/);
    if (!m || !m[2]) return false;
    const op = m[1] ?? "=";
    const bound = parseCore(m[2]);
    if (!bound) return false;
    const c = cmp(v, bound);
    if (op === "=" && c !== 0) return false;
    if (op === ">" && !(c > 0)) return false;
    if (op === ">=" && !(c >= 0)) return false;
    if (op === "<" && !(c < 0)) return false;
    if (op === "<=" && !(c <= 0)) return false;
  }}
  return true;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("1.5.0", ">=1.2.0 <2.0.0"));
assert(!{fn_name}("2.0.0", ">=1.2.0 <2.0.0"));
assert({fn_name}("1.2.0", ">=1.2.0 <=1.2.0"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement SemVer comparator-set evaluator `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: SemVer bump helper (major | minor | patch | prerelease) (4 variants)
    for bump_t, fn_name in [
        ("BumpKind", "bumpSemver"),
        ("ReleaseStep", "incrementVersion"),
        ("SemverBump", "nextSemver"),
        ("VersionBump", "advanceSemver"),
    ]:
        api = f"export type {bump_t} = 'major' | 'minor' | 'patch';\nexport function {fn_name}(version: string, kind: {bump_t}): string | null;"
        code = f"""
export type {bump_t} = "major" | "minor" | "patch";

export function {fn_name}(version: string, kind: {bump_t}): string | null {{
  const m = version.trim().match(/^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)(?:-.+)?$/);
  if (!m) return null;
  const maj = Number(m[1]);
  const min = Number(m[2]);
  const pat = Number(m[3]);
  switch (kind) {{
    case "major": return `${{maj + 1}}.0.0`;
    case "minor": return `${{maj}}.${{min + 1}}.0`;
    case "patch": return `${{maj}}.${{min}}.${{pat + 1}}`;
  }}
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("1.2.3", "major"), "2.0.0");
assertEq({fn_name}("1.2.3", "minor"), "1.3.0");
assertEq({fn_name}("1.2.3", "patch"), "1.2.4");
assertEq({fn_name}("bad", "patch"), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement SemVer version bumper `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Max-satisfying version resolver (4 variants)
    for fn_name in ["maxSatisfyingVersion", "pickHighestMatching", "resolveMaxSemver", "selectLatestCompatible"]:
        api = f"export function {fn_name}(versions: readonly string[], majorConstraint: number): string | null;"
        code = f"""
function parseTuple(v: string): readonly [number, number, number] | null {{
  const m = v.match(/^(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)$/);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] as const : null;
}}

export function {fn_name}(versions: readonly string[], majorConstraint: number): string | null {{
  let bestStr: string | null = null;
  let bestTup: readonly [number, number, number] | null = null;
  for (const v of versions) {{
    const t = parseTuple(v);
    if (!t || t[0] !== majorConstraint) continue;
    if (!bestTup || t[1] > bestTup[1] || (t[1] === bestTup[1] && t[2] > bestTup[2])) {{
      bestTup = t;
      bestStr = v;
    }}
  }}
  return bestStr;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["1.2.0", "1.10.1", "1.9.9", "2.0.0", "bad"], 1), "1.10.1");
assertEq({fn_name}(["2.0.0"], 1), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` selecting the highest stable `major.minor.patch` matching `majorConstraint`.", api, code, test, idx))
        idx += 1

    return out


def _build_cron_duration() -> list[TsSpec]:
    fam = "parse_cron_duration"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Cron single-field expander (`*`, `*/5`, `1-5`, `1,3,10-12/2`) (4 variants)
    for fn_name in ["expandCronField", "parseCronValues", "resolveCronField", "decodeCronPart"]:
        api = f"export function {fn_name}(expr: string, min: number, max: number): number[] | null;"
        code = f"""
export function {fn_name}(expr: string, min: number, max: number): number[] | null {{
  const trimmed = expr.trim();
  if (!trimmed) return null;
  const set = new Set<number>();
  for (const seg of trimmed.split(",")) {{
    const parts = seg.split("/");
    if (parts.length > 2) return null;
    const rangeStr = parts[0];
    const stepStr = parts[1];
    if (rangeStr === undefined || rangeStr === "") return null;
    const step = stepStr === undefined ? 1 : Number(stepStr);
    if (!Number.isInteger(step) || step < 1) return null;
    let start: number;
    let end: number;
    if (rangeStr === "*") {{
      start = min;
      end = max;
    }} else if (rangeStr.includes("-")) {{
      const [loS, hiS, extra] = rangeStr.split("-");
      if (extra !== undefined || !loS || !hiS) return null;
      start = Number(loS);
      end = Number(hiS);
      if (!Number.isInteger(start) || !Number.isInteger(end) || start < min || end > max || start > end) return null;
    }} else {{
      const single = Number(rangeStr);
      if (!Number.isInteger(single) || single < min || single > max) return null;
      start = single;
      end = stepStr === undefined ? single : max;
    }}
    for (let v = start; v <= end; v += step) set.add(v);
  }}
  return [...set].sort((a, b) => a - b);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("*/15", 0, 59), [0, 15, 30, 45]);
assertEq({fn_name}("1-5/2,10", 0, 23), [1, 3, 5, 10]);
assertEq({fn_name}("99", 0, 59), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement cron field parser `{fn_name}` expanding wildcards, ranges, lists, and `/step` syntax into sorted unique integers.", api, code, test, idx))
        idx += 1

    # Archetype 2: Human duration string to milliseconds (`1d2h30m15s500ms`) (4 variants)
    for fn_name in ["parseDurationMs", "decodeHumanDuration", "durationToMillis", "parseSpanToMs"]:
        api = f"export function {fn_name}(input: string): number | null;"
        code = f"""
const UNITS: Readonly<Record<string, number>> = {{
  ms: 1,
  s: 1000,
  m: 60_000,
  h: 3_600_000,
  d: 86_400_000,
}};

export function {fn_name}(input: string): number | null {{
  const s = input.trim();
  if (!s) return null;
  const tokenRe = /(\\d+)(ms|s|m|h|d)/g;
  let total = 0;
  let consumed = 0;
  let match: RegExpExecArray | null;
  while ((match = tokenRe.exec(s)) !== null) {{
    if (match.index !== consumed) return null;
    const numStr = match[1];
    const unit = match[2];
    if (numStr === undefined || unit === undefined) return null;
    const mult = UNITS[unit];
    if (mult === undefined) return null;
    total += Number(numStr) * mult;
    consumed = tokenRe.lastIndex;
    while (consumed < s.length && s[consumed] === " ") consumed++;
    tokenRe.lastIndex = consumed;
  }}
  return consumed === s.length ? total : null;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("1h 30m 15s"), 5_415_000);
assertEq({fn_name}("250ms"), 250);
assertEq({fn_name}("1d2h"), 93_600_000);
assertEq({fn_name}("10x"), null);
assertEq({fn_name}(""), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement human duration parser `{fn_name}` supporting `d`, `h`, `m`, `s`, `ms` tokens with optional spaces.", api, code, test, idx))
        idx += 1

    # Archetype 3: Canonical milliseconds to human duration formatter (4 variants)
    for fn_name in ["formatDurationMs", "encodeHumanDuration", "millisToCompact", "renderDurationMs"]:
        api = f"export function {fn_name}(ms: number): string;"
        code = f"""
export function {fn_name}(ms: number): string {{
  if (!Number.isFinite(ms) || ms < 0) throw new RangeError("ms must be non-negative finite");
  let rem = Math.floor(ms);
  if (rem === 0) return "0ms";
  const units: ReadonlyArray<readonly [string, number]> = [
    ["d", 86_400_000],
    ["h", 3_600_000],
    ["m", 60_000],
    ["s", 1000],
    ["ms", 1],
  ];
  const parts: string[] = [];
  for (const [label, size] of units) {{
    const q = Math.floor(rem / size);
    if (q > 0) {{
      parts.push(`${{q}}${{label}}`);
      rem -= q * size;
    }}
  }}
  return parts.join("");
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(0), "0ms");
assertEq({fn_name}(5_415_250), "1h30m15s250ms");
assertEq({fn_name}(90_000), "1m30s");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement canonical millisecond formatter `{fn_name}` omitting zero units except `'0ms'`.", api, code, test, idx))
        idx += 1

    # Archetype 4: ISO-8601 duration subset parser (`P2DT3H4M5S`) (4 variants)
    for t_name, fn_name in [
        ("IsoDuration", "parseIsoDuration"),
        ("IsoSpan", "decodeIso8601Duration"),
        ("PeriodParts", "parseIsoPeriod"),
        ("IsoTimeSpan", "readIsoDuration"),
    ]:
        api = f"export interface {t_name} {{ readonly days: number; readonly hours: number; readonly minutes: number; readonly seconds: number; readonly totalSeconds: number; }}\nexport function {fn_name}(raw: string): {t_name} | null;"
        code = f"""
export interface {t_name} {{
  readonly days: number;
  readonly hours: number;
  readonly minutes: number;
  readonly seconds: number;
  readonly totalSeconds: number;
}}

export function {fn_name}(raw: string): {t_name} | null {{
  const m = raw.trim().match(/^P(?:(\\d+)D)?(?:T(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+)S)?)?$/);
  if (!m || raw.trim() === "P" || raw.trim() === "PT") return null;
  if (!m[1] && !m[2] && !m[3] && !m[4]) return null;
  const days = m[1] ? Number(m[1]) : 0;
  const hours = m[2] ? Number(m[2]) : 0;
  const minutes = m[3] ? Number(m[3]) : 0;
  const seconds = m[4] ? Number(m[4]) : 0;
  return {{ days, hours, minutes, seconds, totalSeconds: days * 86400 + hours * 3600 + minutes * 60 + seconds }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("P1DT2H3M4S"), {{ days: 1, hours: 2, minutes: 3, seconds: 4, totalSeconds: 93784 }});
assertEq({fn_name}("PT45S"), {{ days: 0, hours: 0, minutes: 0, seconds: 45, totalSeconds: 45 }});
assertEq({fn_name}("P"), null);
assertEq({fn_name}("PT"), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement ISO-8601 duration parser `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 5: 5-field cron matcher against UTC timestamp fields (4 variants)
    for t_name, fn_name in [
        ("CronInstant", "matchesCron5"),
        ("UtcTimeFields", "evalCronExpr"),
        ("ScheduleTick", "cronMatchesTick"),
        ("ClockParts", "testCronSchedule"),
    ]:
        api = f"export interface {t_name} {{ readonly minute: number; readonly hour: number; readonly dayOfMonth: number; readonly month: number; readonly dayOfWeek: number; }}\nexport function {fn_name}(expr: string, t: {t_name}): boolean;"
        code = f"""
export interface {t_name} {{
  readonly minute: number;
  readonly hour: number;
  readonly dayOfMonth: number;
  readonly month: number;
  readonly dayOfWeek: number;
}}

function fieldMatches(spec: string, val: number): boolean {{
  for (const part of spec.split(",")) {{
    const [rangePart, stepStr] = part.split("/");
    if (!rangePart) return false;
    const step = stepStr ? Number(stepStr) : 1;
    if (!Number.isInteger(step) || step < 1) return false;
    if (rangePart === "*") {{
      if (val % step === 0) return true;
    }} else if (rangePart.includes("-")) {{
      const [loS, hiS] = rangePart.split("-");
      const lo = Number(loS), hi = Number(hiS);
      if (val >= lo && val <= hi && (val - lo) % step === 0) return true;
    }} else {{
      if (val === Number(rangePart)) return true;
    }}
  }}
  return false;
}}

export function {fn_name}(expr: string, t: {t_name}): boolean {{
  const f = expr.trim().split(/\\s+/);
  if (f.length !== 5) return false;
  return (
    fieldMatches(f[0] as string, t.minute) &&
    fieldMatches(f[1] as string, t.hour) &&
    fieldMatches(f[2] as string, t.dayOfMonth) &&
    fieldMatches(f[3] as string, t.month) &&
    fieldMatches(f[4] as string, t.dayOfWeek)
  );
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("*/15 9-17 * * 1-5", {{ minute: 30, hour: 12, dayOfMonth: 4, month: 6, dayOfWeek: 3 }}));
assert(!{fn_name}("*/15 9-17 * * 1-5", {{ minute: 30, hour: 12, dayOfMonth: 4, month: 6, dayOfWeek: 0 }}));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement 5-field cron matcher `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Next-matching minute finder within 24h window for `minute hour` cron (4 variants)
    for t_name, fn_name in [
        ("MinuteHour", "nextCronMinuteHour"),
        ("DayTimeSlot", "findNextRunSlot"),
        ("ClockMatch", "nextScheduleTime"),
        ("DailyTick", "findNextDailyTick"),
    ]:
        api = f"export interface {t_name} {{ readonly hour: number; readonly minute: number; }}\nexport function {fn_name}(minuteSpec: string, hourSpec: string, after: {t_name}): {t_name} | null;"
        code = f"""
export interface {t_name} {{
  readonly hour: number;
  readonly minute: number;
}}

function expand(spec: string, min: number, max: number): Set<number> | null {{
  const set = new Set<number>();
  for (const part of spec.split(",")) {{
    const [r, st] = part.split("/");
    const step = st ? Number(st) : 1;
    if (!r || !Number.isInteger(step) || step < 1) return null;
    if (r === "*") {{
      for (let v = min; v <= max; v += step) set.add(v);
    }} else if (r.includes("-")) {{
      const [a, b] = r.split("-").map(Number);
      if (a === undefined || b === undefined || !Number.isInteger(a) || !Number.isInteger(b) || a > b) return null;
      for (let v = a; v <= b; v += step) if (v >= min && v <= max) set.add(v);
    }} else {{
      const v = Number(r);
      if (!Number.isInteger(v) || v < min || v > max) return null;
      set.add(v);
    }}
  }}
  return set;
}}

export function {fn_name}(minuteSpec: string, hourSpec: string, after: {t_name}): {t_name} | null {{
  const mins = expand(minuteSpec, 0, 59);
  const hrs = expand(hourSpec, 0, 23);
  if (!mins || !hrs || mins.size === 0 || hrs.size === 0) return null;
  const startTotal = after.hour * 60 + after.minute + 1;
  for (let offset = 0; offset < 1440; offset++) {{
    const cur = (startTotal + offset) % 1440;
    const h = Math.floor(cur / 60);
    const m = cur % 60;
    if (hrs.has(h) && mins.has(m)) return {{ hour: h, minute: m }};
  }}
  return null;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("0,30", "9-10", {{ hour: 9, minute: 0 }}), {{ hour: 9, minute: 30 }});
assertEq({fn_name}("15", "8", {{ hour: 23, minute: 50 }}), {{ hour: 8, minute: 15 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement `{fn_name}` finding the next strictly-later `(hour, minute)` matching cron minute/hour expressions with midnight wraparound.", api, code, test, idx))
        idx += 1

    return out


def _build_glob_pattern() -> list[TsSpec]:
    fam = "parse_glob_pattern"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Classic `*` and `?` wildcard matcher (DP / O(N*M) no catastrophic backtracking) (4 variants)
    for fn_name in ["matchSimpleGlob", "wildcardMatch", "testGlobPattern", "globMatchesText"]:
        api = f"export function {fn_name}(pattern: string, text: string): boolean;"
        code = f"""
export function {fn_name}(pattern: string, text: string): boolean {{
  let pi = 0, ti = 0, starIdx = -1, matchIdx = 0;
  while (ti < text.length) {{
    if (pi < pattern.length && (pattern[pi] === "?" || pattern[pi] === text[ti])) {{
      pi++;
      ti++;
    }} else if (pi < pattern.length && pattern[pi] === "*") {{
      starIdx = pi++;
      matchIdx = ti;
    }} else if (starIdx !== -1) {{
      pi = starIdx + 1;
      ti = ++matchIdx;
    }} else {{
      return false;
    }}
  }}
  while (pi < pattern.length && pattern[pi] === "*") pi++;
  return pi === pattern.length;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("a*c?e", "abbbbcde"));
assert(!{fn_name}("a*c?e", "abbbbce"));
assert({fn_name}("***", ""));
assert(!{fn_name}("?", ""));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement O(N*M) backtracking-free `*`/`?` glob matcher `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Path-segment glob with `**` globstar (4 variants)
    for fn_name in ["matchPathGlob", "globstarMatch", "matchFilePath", "testPathPattern"]:
        api = f"export function {fn_name}(pattern: string, path: string): boolean;"
        code = f"""
function matchSeg(pat: string, seg: string): boolean {{
  let p = 0, s = 0, star = -1, mark = 0;
  while (s < seg.length) {{
    if (p < pat.length && (pat[p] === "?" || pat[p] === seg[s])) {{ p++; s++; }}
    else if (p < pat.length && pat[p] === "*") {{ star = p++; mark = s; }}
    else if (star !== -1) {{ p = star + 1; s = ++mark; }}
    else return false;
  }}
  while (p < pat.length && pat[p] === "*") p++;
  return p === pat.length;
}}

export function {fn_name}(pattern: string, path: string): boolean {{
  const pSegs = pattern.split("/").filter((s) => s.length > 0);
  const sSegs = path.split("/").filter((s) => s.length > 0);
  const memo = new Map<string, boolean>();
  const dp = (i: number, j: number): boolean => {{
    const key = `${{i}}:${{j}}`;
    const cached = memo.get(key);
    if (cached !== undefined) return cached;
    let ans = false;
    if (i === pSegs.length && j === sSegs.length) ans = true;
    else if (i < pSegs.length) {{
      const p = pSegs[i] as string;
      if (p === "**") {{
        ans = dp(i + 1, j) || (j < sSegs.length && dp(i, j + 1));
      }} else if (j < sSegs.length && matchSeg(p, sSegs[j] as string)) {{
        ans = dp(i + 1, j + 1);
      }}
    }}
    memo.set(key, ans);
    return ans;
  }};
  return dp(0, 0);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("src/**/*.ts", "src/a/b/c.ts"));
assert({fn_name}("src/**/*.ts", "src/index.ts"));
assert(!{fn_name}("src/*.ts", "src/a/index.ts"));
assert({fn_name}("**/test_*.ts", "test_one.ts"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement path-segment glob matcher `{fn_name}` supporting `**` zero-or-more directory matching, `*`, and `?`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Brace expansion `{a,b,c}` expander (4 variants)
    for fn_name in ["expandBraces", "expandGlobBraces", "unfoldBracePattern", "resolveBraceSet"]:
        api = f"export function {fn_name}(pattern: string): string[];"
        code = f"""
export function {fn_name}(pattern: string): string[] {{
  const open = pattern.indexOf("{{");
  if (open < 0) return [pattern];
  let depth = 0;
  let close = -1;
  const parts: string[] = [];
  let start = open + 1;
  for (let i = open; i < pattern.length; i++) {{
    const ch = pattern[i];
    if (ch === "{{") depth++;
    else if (ch === "}}") {{
      depth--;
      if (depth === 0) {{
        parts.push(pattern.slice(start, i));
        close = i;
        break;
      }}
    }} else if (ch === "," && depth === 1) {{
      parts.push(pattern.slice(start, i));
      start = i + 1;
    }}
  }}
  if (close < 0) return [pattern];
  const prefix = pattern.slice(0, open);
  const suffix = pattern.slice(close + 1);
  const out: string[] = [];
  for (const alt of parts) {{
    for (const expanded of {fn_name}(prefix + alt + suffix)) {{
      out.push(expanded);
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("src/{{a,b}}.{{ts,js}}"), ["src/a.ts", "src/a.js", "src/b.ts", "src/b.js"]);
assertEq({fn_name}("plain.ts"), ["plain.ts"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement recursive brace expander `{fn_name}` expanding `{{a,b}}` groups in order.", api, code, test, idx))
        idx += 1

    # Archetype 4: Character-class glob matcher (`[a-z]`, `[!0-9]`, `*`, `?`) (4 variants)
    for fn_name in ["matchCharClassGlob", "globWithClasses", "evalClassGlob", "testClassPattern"]:
        api = f"export function {fn_name}(pattern: string, text: string): boolean;"
        code = f"""
function globToRegex(pattern: string): RegExp {{
  let re = "^";
  for (let i = 0; i < pattern.length; i++) {{
    const ch = pattern[i] as string;
    if (ch === "*") re += ".*";
    else if (ch === "?") re += ".";
    else if (ch === "[") {{
      const end = pattern.indexOf("]", i + 1);
      if (end > i + 1) {{
        let body = pattern.slice(i + 1, end);
        if (body.startsWith("!")) body = "^" + body.slice(1);
        re += `[${{body}}]`;
        i = end;
      }} else {{
        re += "\\\\[";
      }}
    }} else {{
      re += ch.replace(/[.+^${{}}()|\\\\]/g, "\\\\$&");
    }}
  }}
  re += "$";
  return new RegExp(re);
}}

export function {fn_name}(pattern: string, text: string): boolean {{
  return globToRegex(pattern).test(text);
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assert({fn_name}("file_[0-9].ts", "file_7.ts"));
assert(!{fn_name}("file_[0-9].ts", "file_a.ts"));
assert({fn_name}("[!0-9]*.log", "app.log"));
assert(!{fn_name}("[!0-9]*.log", "9app.log"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement character-class glob matcher `{fn_name}` supporting `[a-z]`, `[!0-9]`, `*`, and `?`.", api, code, test, idx))
        idx += 1

    # Archetype 5: Gitignore-style ordered include/negate rule evaluator (4 variants)
    for fn_name in ["isIgnoredByRules", "evaluateIgnoreRules", "checkIgnoreList", "matchIgnoreRules"]:
        api = f"export function {fn_name}(rules: readonly string[], path: string): boolean;"
        code = f"""
function simpleMatch(pat: string, text: string): boolean {{
  const escaped = pat
    .replace(/[.+^${{}}()|[\\]\\\\]/g, "\\\\$&")
    .replace(/\\*/g, ".*")
    .replace(/\\?/g, ".");
  return new RegExp(`^${{escaped}}$`).test(text);
}}

export function {fn_name}(rules: readonly string[], path: string): boolean {{
  let ignored = false;
  for (const raw of rules) {{
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const negated = line.startsWith("!");
    const pat = negated ? line.slice(1) : line;
    if (simpleMatch(pat, path)) {{
      ignored = !negated;
    }}
  }}
  return ignored;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const rules = ["*.log", "!keep.log", "# comment"];
assert({fn_name}(rules, "app.log"));
assert(!{fn_name}(rules, "keep.log"));
assert(!{fn_name}(rules, "app.ts"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement ordered gitignore-style rule matcher `{fn_name}` supporting `#` comments and `!` negation overrides.", api, code, test, idx))
        idx += 1

    # Archetype 6: POSIX path normalizer (`.` / `..` / redundant slashes) (4 variants)
    for fn_name in ["normalizePosixPath", "cleanRelPath", "canonicalizePath", "resolveDotSegments"]:
        api = f"export function {fn_name}(rawPath: string): string;"
        code = f"""
export function {fn_name}(rawPath: string): string {{
  const abs = rawPath.startsWith("/");
  const stack: string[] = [];
  for (const seg of rawPath.split("/")) {{
    if (seg === "" || seg === ".") continue;
    if (seg === "..") {{
      if (stack.length > 0 && stack[stack.length - 1] !== "..") {{
        stack.pop();
      }} else if (!abs) {{
        stack.push("..");
      }}
    }} else {{
      stack.push(seg);
    }}
  }}
  const joined = stack.join("/");
  if (abs) return "/" + joined;
  return joined || ".";
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("/a/b/../c//./d/"), "/a/c/d");
assertEq({fn_name}("a/../../b"), "../b");
assertEq({fn_name}("./"), ".");
assertEq({fn_name}("/../../x"), "/x");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement POSIX path normalizer `{fn_name}` collapsing `//`, `.`, and `..` cleanly.", api, code, test, idx))
        idx += 1

    return out


def _build_lru_cache() -> list[TsSpec]:
    fam = "ds_lru_cache"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: O(1) Map-backed LRU cache with eviction callback (4 variants)
    for cls_name in ["StrictLruCache", "BoundedLruMap", "EvictingLru", "FastLruStore"]:
        api = f"export class {cls_name}<K, V> {{ constructor(capacity: number, onEvict?: (key: K, value: V) => void); get(key: K): V | undefined; set(key: K, value: V): void; has(key: K): boolean; delete(key: K): boolean; readonly size: number; keysRecentFirst(): K[]; }}"
        code = f"""
export class {cls_name}<K, V> {{
  private readonly capacity: number;
  private readonly onEvict: ((key: K, value: V) => void) | undefined;
  private readonly map = new Map<K, V>();

  constructor(capacity: number, onEvict?: (key: K, value: V) => void) {{
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError("capacity must be >= 1");
    this.capacity = capacity;
    this.onEvict = onEvict;
  }}

  get size(): number {{ return this.map.size; }}
  has(key: K): boolean {{ return this.map.has(key); }}
  delete(key: K): boolean {{ return this.map.delete(key); }}

  get(key: K): V | undefined {{
    if (!this.map.has(key)) return undefined;
    const val = this.map.get(key) as V;
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }}

  set(key: K, value: V): void {{
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, value);
    if (this.map.size > this.capacity) {{
      const oldest = this.map.keys().next().value;
      if (oldest !== undefined) {{
        const evVal = this.map.get(oldest) as V;
        this.map.delete(oldest);
        this.onEvict?.(oldest, evVal);
      }}
    }}
  }}

  keysRecentFirst(): K[] {{
    return [...this.map.keys()].reverse();
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const evicted: string[] = [];
const c = new {cls_name}<string, number>(2, (k, v) => evicted.push(`${{k}}:${{v}}`));
c.set("a", 1); c.set("b", 2);
assertEq(c.get("a"), 1);
c.set("c", 3);
assertEq(evicted, ["b:2"]);
assertEq(c.keysRecentFirst(), ["c", "a"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement O(1) LRU cache `{cls_name}<K, V>` with `onEvict` hook and `keysRecentFirst()`.", api, code, test, idx))
        idx += 1

    # Archetype 2: TTL-expiring LRU cache with injectable clock (4 variants)
    for cls_name in ["TtlLruCache", "ExpiringLruStore", "TimedLruMap", "DecayLruCache"]:
        api = f"export class {cls_name}<K, V> {{ constructor(capacity: number, ttlMs: number, now?: () => number); set(key: K, value: V, customTtlMs?: number): void; get(key: K): V | undefined; prune(): number; }}"
        code = f"""
export class {cls_name}<K, V> {{
  private readonly capacity: number;
  private readonly ttlMs: number;
  private readonly now: () => number;
  private readonly map = new Map<K, {{ value: V; exp: number }}>();

  constructor(capacity: number, ttlMs: number, now?: () => number) {{
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError("capacity >= 1");
    this.capacity = capacity;
    this.ttlMs = Math.max(0, ttlMs);
    this.now = now ?? (() => Date.now());
  }}

  prune(): number {{
    const cur = this.now();
    let removed = 0;
    for (const [k, e] of [...this.map.entries()]) {{
      if (e.exp <= cur) {{
        this.map.delete(k);
        removed++;
      }}
    }}
    return removed;
  }}

  get(key: K): V | undefined {{
    const entry = this.map.get(key);
    if (!entry) return undefined;
    if (entry.exp <= this.now()) {{
      this.map.delete(key);
      return undefined;
    }}
    this.map.delete(key);
    this.map.set(key, entry);
    return entry.value;
  }}

  set(key: K, value: V, customTtlMs?: number): void {{
    const exp = this.now() + Math.max(0, customTtlMs ?? this.ttlMs);
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, {{ value, exp }});
    if (this.map.size > this.capacity) {{
      this.prune();
      while (this.map.size > this.capacity) {{
        const oldest = this.map.keys().next().value;
        if (oldest === undefined) break;
        this.map.delete(oldest);
      }}
    }}
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
let t = 0;
const c = new {cls_name}<string, string>(2, 50, () => t);
c.set("a", "1");
t = 20; c.set("b", "2");
t = 55;
assertEq(c.get("a"), undefined);
assertEq(c.get("b"), "2");
c.set("c", "3");
assertEq(c.get("c"), "3");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement TTL-aware LRU cache `{cls_name}<K, V>` pruning expired items before evicting live entries.", api, code, test, idx))
        idx += 1

    # Archetype 3: Byte/weight-bounded LRU cache (4 variants)
    for cls_name in ["WeightedLruCache", "ByteBudgetLru", "SizedLruStore", "MemoryCappedLru"]:
        api = f"export class {cls_name}<K, V> {{ constructor(maxWeight: number, weightOf: (v: V) => number); set(key: K, value: V): boolean; get(key: K): V | undefined; readonly totalWeight: number; }}"
        code = f"""
export class {cls_name}<K, V> {{
  private readonly maxWeight: number;
  private readonly weightOf: (v: V) => number;
  private readonly map = new Map<K, {{ value: V; weight: number }}>();
  private curWeight = 0;

  constructor(maxWeight: number, weightOf: (v: V) => number) {{
    this.maxWeight = Math.max(1, maxWeight);
    this.weightOf = weightOf;
  }}

  get totalWeight(): number {{ return this.curWeight; }}

  get(key: K): V | undefined {{
    const hit = this.map.get(key);
    if (!hit) return undefined;
    this.map.delete(key);
    this.map.set(key, hit);
    return hit.value;
  }}

  set(key: K, value: V): boolean {{
    const weight = Math.max(0, this.weightOf(value));
    if (weight > this.maxWeight) return false;
    const prev = this.map.get(key);
    if (prev) {{
      this.curWeight -= prev.weight;
      this.map.delete(key);
    }}
    while (this.curWeight + weight > this.maxWeight && this.map.size > 0) {{
      const oldest = this.map.keys().next().value;
      if (oldest === undefined) break;
      const oldEntry = this.map.get(oldest);
      if (oldEntry) this.curWeight -= oldEntry.weight;
      this.map.delete(oldest);
    }}
    this.map.set(key, {{ value, weight }});
    this.curWeight += weight;
    return true;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const c = new {cls_name}<string, string>(10, (s) => s.length);
assert(c.set("a", "12345"));
assert(c.set("b", "67890"));
assertEq(c.totalWeight, 10);
assert(c.set("c", "1234"));
assertEq(c.get("a"), undefined);
assertEq(c.totalWeight, 9);
assert(!c.set("huge", "01234567890"));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement weight-bounded LRU cache `{cls_name}<K, V>` rejecting items heavier than `maxWeight`.", api, code, test, idx))
        idx += 1

    # Archetype 4: LFU (Least Frequently Used with LRU tie-break) cache (4 variants)
    for cls_name in ["StrictLfuCache", "FreqEvictCache", "LfuStore", "MinFreqCache"]:
        api = f"export class {cls_name}<K, V> {{ constructor(capacity: number); get(key: K): V | undefined; set(key: K, value: V): void; readonly size: number; }}"
        code = f"""
export class {cls_name}<K, V> {{
  private readonly capacity: number;
  private readonly values = new Map<K, {{ value: V; freq: number }}>();
  private readonly buckets = new Map<number, Set<K>>();
  private minFreq = 0;

  constructor(capacity: number) {{
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError("capacity >= 1");
    this.capacity = capacity;
  }}

  get size(): number {{ return this.values.size; }}

  private touch(key: K, entry: {{ value: V; freq: number }}): void {{
    const oldSet = this.buckets.get(entry.freq);
    oldSet?.delete(key);
    if (oldSet && oldSet.size === 0) {{
      this.buckets.delete(entry.freq);
      if (this.minFreq === entry.freq) this.minFreq++;
    }}
    entry.freq++;
    let nextSet = this.buckets.get(entry.freq);
    if (!nextSet) {{
      nextSet = new Set<K>();
      this.buckets.set(entry.freq, nextSet);
    }}
    nextSet.add(key);
  }}

  get(key: K): V | undefined {{
    const entry = this.values.get(key);
    if (!entry) return undefined;
    this.touch(key, entry);
    return entry.value;
  }}

  set(key: K, value: V): void {{
    const existing = this.values.get(key);
    if (existing) {{
      existing.value = value;
      this.touch(key, existing);
      return;
    }}
    if (this.values.size >= this.capacity) {{
      const minSet = this.buckets.get(this.minFreq);
      const victim = minSet?.values().next().value;
      if (victim !== undefined) {{
        minSet?.delete(victim);
        if (minSet && minSet.size === 0) this.buckets.delete(this.minFreq);
        this.values.delete(victim);
      }}
    }}
    this.values.set(key, {{ value, freq: 1 }});
    let set1 = this.buckets.get(1);
    if (!set1) {{
      set1 = new Set<K>();
      this.buckets.set(1, set1);
    }}
    set1.add(key);
    this.minFreq = 1;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const c = new {cls_name}<string, number>(2);
c.set("a", 1); c.set("b", 2);
assertEq(c.get("a"), 1);
c.set("c", 3);
assertEq(c.get("b"), undefined);
assertEq(c.get("a"), 1);
assertEq(c.get("c"), 3);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement O(1) LFU cache `{cls_name}<K, V>` breaking frequency ties by least-recently-used.", api, code, test, idx))
        idx += 1

    # Archetype 5: Snapshot / Restore LRU cache with hit/miss metrics (4 variants)
    for st_t, cls_name in [
        ("CacheMetrics", "ObservableLru"),
        ("LruStats", "InstrumentedLru"),
        ("HitStats", "TrackedLruCache"),
        ("CacheReport", "SnapshotLru"),
    ]:
        api = f"export interface {st_t} {{ readonly hits: number; readonly misses: number; readonly size: number; }}\nexport class {cls_name}<K, V> {{ constructor(capacity: number); get(key: K): V | undefined; set(key: K, value: V): void; snapshot(): Array<readonly [K, V]>; stats(): {st_t}; }}"
        code = f"""
export interface {st_t} {{
  readonly hits: number;
  readonly misses: number;
  readonly size: number;
}}

export class {cls_name}<K, V> {{
  private readonly capacity: number;
  private readonly map = new Map<K, V>();
  private hits = 0;
  private misses = 0;

  constructor(capacity: number) {{
    if (!Number.isInteger(capacity) || capacity < 1) throw new RangeError("capacity >= 1");
    this.capacity = capacity;
  }}

  get(key: K): V | undefined {{
    if (!this.map.has(key)) {{
      this.misses++;
      return undefined;
    }}
    this.hits++;
    const v = this.map.get(key) as V;
    this.map.delete(key);
    this.map.set(key, v);
    return v;
  }}

  set(key: K, value: V): void {{
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, value);
    if (this.map.size > this.capacity) {{
      const oldest = this.map.keys().next().value;
      if (oldest !== undefined) this.map.delete(oldest);
    }}
  }}

  snapshot(): Array<readonly [K, V]> {{
    return [...this.map.entries()];
  }}

  stats(): {st_t} {{
    return {{ hits: this.hits, misses: this.misses, size: this.map.size }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const c = new {cls_name}<string, number>(2);
c.set("a", 1); c.set("b", 2);
assertEq(c.get("a"), 1);
assertEq(c.get("z"), undefined);
assertEq(c.snapshot(), [["b", 2], ["a", 1]]);
assertEq(c.stats(), {{ hits: 1, misses: 1, size: 2 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement instrumented LRU cache `{cls_name}<K, V>` with `snapshot()` (oldest-to-newest) and hit/miss `stats()`.", api, code, test, idx))
        idx += 1

    # Archetype 6: Scan-resistant 2-segment (probation + protected) LRU cache (4 variants)
    for cls_name in ["SegmentedLru", "TwoQueueLru", "ProbationLru", "SlruCache"]:
        api = f"export class {cls_name}<K, V> {{ constructor(probationCap: number, protectedCap: number); set(key: K, value: V): void; get(key: K): V | undefined; isProtected(key: K): boolean; }}"
        code = f"""
export class {cls_name}<K, V> {{
  private readonly probationCap: number;
  private readonly protectedCap: number;
  private readonly probation = new Map<K, V>();
  private readonly prot = new Map<K, V>();

  constructor(probationCap: number, protectedCap: number) {{
    this.probationCap = Math.max(1, Math.floor(probationCap));
    this.protectedCap = Math.max(1, Math.floor(protectedCap));
  }}

  isProtected(key: K): boolean {{
    return this.prot.has(key);
  }}

  private evictIfFull(m: Map<K, V>, cap: number): [K, V] | undefined {{
    if (m.size <= cap) return undefined;
    const oldest = m.keys().next().value;
    if (oldest === undefined) return undefined;
    const val = m.get(oldest) as V;
    m.delete(oldest);
    return [oldest, val];
  }}

  get(key: K): V | undefined {{
    if (this.prot.has(key)) {{
      const v = this.prot.get(key) as V;
      this.prot.delete(key);
      this.prot.set(key, v);
      return v;
    }}
    if (this.probation.has(key)) {{
      const v = this.probation.get(key) as V;
      this.probation.delete(key);
      this.prot.set(key, v);
      const demoted = this.evictIfFull(this.prot, this.protectedCap);
      if (demoted) {{
        this.probation.set(demoted[0], demoted[1]);
        this.evictIfFull(this.probation, this.probationCap);
      }}
      return v;
    }}
    return undefined;
  }}

  set(key: K, value: V): void {{
    if (this.prot.has(key)) {{
      this.prot.delete(key);
      this.prot.set(key, value);
      return;
    }}
    if (this.probation.has(key)) this.probation.delete(key);
    this.probation.set(key, value);
    this.evictIfFull(this.probation, this.probationCap);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const c = new {cls_name}<string, number>(2, 1);
c.set("a", 1); c.set("b", 2);
assert(!c.isProtected("a"));
assertEq(c.get("a"), 1);
assert(c.isProtected("a"));
c.set("c", 3); c.set("d", 4);
assertEq(c.get("a"), 1);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement 2-segment scan-resistant SLRU cache `{cls_name}<K, V>` promoting probation hits to protected and demoting overflow back to probation.", api, code, test, idx))
        idx += 1

    return out


def _build_interval_ops() -> list[TsSpec]:
    fam = "ds_interval_ops"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: Merge overlapping & touching intervals (4 variants)
    for iv_t, fn_name in [
        ("NumSpan", "mergeIntervals"),
        ("RangeSeg", "coalesceRanges"),
        ("ClosedSpan", "unionIntervals"),
        ("TimeSpan", "consolidateSpans"),
    ]:
        api = f"export interface {iv_t} {{ readonly start: number; readonly end: number; }}\nexport function {fn_name}(intervals: readonly {iv_t}[]): {iv_t}[];"
        code = f"""
export interface {iv_t} {{
  readonly start: number;
  readonly end: number;
}}

export function {fn_name}(intervals: readonly {iv_t}[]): {iv_t}[] {{
  if (intervals.length === 0) return [];
  const sorted = [...intervals].sort((a, b) => a.start - b.start || a.end - b.end);
  const out: Array<{{ start: number; end: number }}> = [];
  for (const cur of sorted) {{
    const last = out[out.length - 1];
    if (last === undefined || cur.start > last.end) {{
      out.push({{ start: cur.start, end: cur.end }});
    }} else if (cur.end > last.end) {{
      last.end = cur.end;
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ start: 5, end: 8 }}, {{ start: 1, end: 3 }}, {{ start: 3, end: 6 }}]), [{{ start: 1, end: 8 }}]);
assertEq({fn_name}([]), []);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` merging overlapping and adjacent `[start, end]` intervals.", api, code, test, idx))
        idx += 1

    # Archetype 2: Two-pointer intersection of two sorted disjoint interval lists (4 variants)
    for iv_t, fn_name in [
        ("SegPair", "intersectIntervalLists"),
        ("WindowSeg", "overlapTwoSchedules"),
        ("BoundSeg", "intersectDisjointSpans"),
        ("SpanBlock", "findCommonSpans"),
    ]:
        api = f"export interface {iv_t} {{ readonly start: number; readonly end: number; }}\nexport function {fn_name}(a: readonly {iv_t}[], b: readonly {iv_t}[]): {iv_t}[];"
        code = f"""
export interface {iv_t} {{
  readonly start: number;
  readonly end: number;
}}

export function {fn_name}(a: readonly {iv_t}[], b: readonly {iv_t}[]): {iv_t}[] {{
  const out: {iv_t}[] = [];
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {{
    const ia = a[i];
    const ib = b[j];
    if (ia === undefined || ib === undefined) break;
    const lo = Math.max(ia.start, ib.start);
    const hi = Math.min(ia.end, ib.end);
    if (lo < hi) out.push({{ start: lo, end: hi }});
    if (ia.end < ib.end) i++;
    else j++;
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ start: 0, end: 5 }}, {{ start: 10, end: 20 }}], [{{ start: 3, end: 12 }}, {{ start: 15, end: 25 }}]), [{{ start: 3, end: 5 }}, {{ start: 10, end: 12 }}, {{ start: 15, end: 20 }}]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement O(N+M) half-open interval list intersection `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Sweep-line max concurrent overlap counter (4 variants)
    for iv_t, fn_name in [
        ("MeetingSpan", "maxConcurrentOverlaps"),
        ("ActiveWindow", "peakOverlapCount"),
        ("JobInterval", "sweepMaxConcurrency"),
        ("LeaseSpan", "maxActiveLeases"),
    ]:
        api = f"export interface {iv_t} {{ readonly start: number; readonly end: number; }}\nexport function {fn_name}(spans: readonly {iv_t}[]): number;"
        code = f"""
export interface {iv_t} {{
  readonly start: number;
  readonly end: number;
}}

export function {fn_name}(spans: readonly {iv_t}[]): number {{
  const events: Array<readonly [number, number]> = [];
  for (const s of spans) {{
    if (s.end <= s.start) continue;
    events.push([s.start, 1], [s.end, -1]);
  }}
  events.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let cur = 0, peak = 0;
  for (const [, delta] of events) {{
    cur += delta;
    if (cur > peak) peak = cur;
  }}
  return peak;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ start: 0, end: 10 }}, {{ start: 5, end: 15 }}, {{ start: 10, end: 20 }}, {{ start: 6, end: 9 }}]), 3);
assertEq({fn_name}([]), 0);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement sweep-line peak overlap counter `{fn_name}` treating `[start, end)` as half-open (touching endpoints do not overlap).", api, code, test, idx))
        idx += 1

    # Archetype 4: Subtract busy intervals from a bounding window (free-slot complement) (4 variants)
    for iv_t, fn_name in [
        ("SlotRange", "subtractBusyIntervals"),
        ("AvailWindow", "computeFreeWindows"),
        ("DayBlock", "findFreeBlocks"),
        ("OpenSpan", "complementIntervals"),
    ]:
        api = f"export interface {iv_t} {{ readonly start: number; readonly end: number; }}\nexport function {fn_name}(bounds: {iv_t}, busy: readonly {iv_t}[]): {iv_t}[];"
        code = f"""
export interface {iv_t} {{
  readonly start: number;
  readonly end: number;
}}

export function {fn_name}(bounds: {iv_t}, busy: readonly {iv_t}[]): {iv_t}[] {{
  if (bounds.end <= bounds.start) return [];
  const clipped = busy
    .map((b) => ({{ start: Math.max(bounds.start, b.start), end: Math.min(bounds.end, b.end) }}))
    .filter((b) => b.end > b.start)
    .sort((a, b) => a.start - b.start || a.end - b.end);
  const free: {iv_t}[] = [];
  let cursor = bounds.start;
  for (const b of clipped) {{
    if (b.start > cursor) free.push({{ start: cursor, end: b.start }});
    if (b.end > cursor) cursor = b.end;
  }}
  if (cursor < bounds.end) free.push({{ start: cursor, end: bounds.end }});
  return free;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ start: 0, end: 24 }}, [{{ start: -5, end: 4 }}, {{ start: 10, end: 12 }}, {{ start: 11, end: 15 }}]), [{{ start: 4, end: 10 }}, {{ start: 15, end: 24 }}]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` returning the free complement intervals within `bounds` after removing `busy` spans.", api, code, test, idx))
        idx += 1

    # Archetype 5: Indexed Interval Store with point & overlap queries (4 variants)
    for iv_t, cls_name in [
        ("LabeledSpan", "IntervalIndex"),
        ("TaggedRange", "SpanLookupIndex"),
        ("NamedInterval", "IntervalCatalog"),
        ("KeyedSpan", "RangeQueryIndex"),
    ]:
        api = f"export interface {iv_t}<T> {{ readonly start: number; readonly end: number; readonly data: T; }}\nexport class {cls_name}<T> {{ constructor(items: readonly {iv_t}<T>[]); atPoint(x: number): T[]; overlapping(start: number, end: number): T[]; }}"
        code = f"""
export interface {iv_t}<T> {{
  readonly start: number;
  readonly end: number;
  readonly data: T;
}}

export class {cls_name}<T> {{
  private readonly items: readonly {iv_t}<T>[];

  constructor(items: readonly {iv_t}<T>[]) {{
    this.items = [...items].sort((a, b) => a.start - b.start || a.end - b.end);
  }}

  atPoint(x: number): T[] {{
    const out: T[] = [];
    for (const it of this.items) {{
      if (it.start > x) break;
      if (x < it.end) out.push(it.data);
    }}
    return out;
  }}

  overlapping(start: number, end: number): T[] {{
    if (end <= start) return [];
    const out: T[] = [];
    for (const it of this.items) {{
      if (it.start >= end) break;
      if (it.end > start) out.push(it.data);
    }}
    return out;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const idx = new {cls_name}([{{ start: 10, end: 20, data: "b" }}, {{ start: 0, end: 12, data: "a" }}, {{ start: 25, end: 30, data: "c" }}]);
assertEq(idx.atPoint(11), ["a", "b"]);
assertEq(idx.overlapping(15, 26), ["b", "c"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement sorted interval query index `{cls_name}<T>` using half-open `[start, end)` semantics.", api, code, test, idx))
        idx += 1

    # Archetype 6: Total covered length of union of intervals (4 variants)
    for iv_t, fn_name in [
        ("CoverSpan", "totalCoveredLength"),
        ("LineSeg", "measureUnionLength"),
        ("ActiveSeg", "coveredSpanSum"),
        ("ExtentSeg", "sumUnionCoverage"),
    ]:
        api = f"export interface {iv_t} {{ readonly start: number; readonly end: number; }}\nexport function {fn_name}(segments: readonly {iv_t}[]): number;"
        code = f"""
export interface {iv_t} {{
  readonly start: number;
  readonly end: number;
}}

export function {fn_name}(segments: readonly {iv_t}[]): number {{
  const valid = segments.filter((s) => s.end > s.start).sort((a, b) => a.start - b.start || a.end - b.end);
  let total = 0;
  let curStart: number | undefined;
  let curEnd = 0;
  for (const s of valid) {{
    if (curStart === undefined) {{
      curStart = s.start;
      curEnd = s.end;
    }} else if (s.start <= curEnd) {{
      if (s.end > curEnd) curEnd = s.end;
    }} else {{
      total += curEnd - curStart;
      curStart = s.start;
      curEnd = s.end;
    }}
  }}
  if (curStart !== undefined) total += curEnd - curStart;
  return total;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([{{ start: 1, end: 5 }}, {{ start: 3, end: 8 }}, {{ start: 10, end: 12 }}]), 9);
assertEq({fn_name}([]), 0);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` computing total non-overlapping length covered by `[start, end]` segments.", api, code, test, idx))
        idx += 1

    return out


def _build_diff_lcs() -> list[TsSpec]:
    fam = "ds_diff_lcs"
    out: list[TsSpec] = []
    idx = 0

    # Archetype 1: LCS-based line diff emitting keep / add / del edit ops (4 variants)
    for op_t, fn_name in [
        ("LineDiffOp", "diffLinesLcs"),
        ("EditStep", "computeLineDiff"),
        ("SeqDiffOp", "buildLcsDiff"),
        ("DeltaLine", "diffSequences"),
    ]:
        api = f"export type {op_t} = {{ readonly op: 'keep'; readonly line: string }} | {{ readonly op: 'del'; readonly line: string }} | {{ readonly op: 'add'; readonly line: string }};\nexport function {fn_name}(before: readonly string[], after: readonly string[]): {op_t}[];"
        code = f"""
export type {op_t} =
  | {{ readonly op: "keep"; readonly line: string }}
  | {{ readonly op: "del"; readonly line: string }}
  | {{ readonly op: "add"; readonly line: string }};

export function {fn_name}(before: readonly string[], after: readonly string[]): {op_t}[] {{
  const m = before.length;
  const n = after.length;
  const dp: number[][] = Array.from({{ length: m + 1 }}, () => new Array<number>(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {{
    for (let j = n - 1; j >= 0; j--) {{
      const row = dp[i]!;
      const nextRow = dp[i + 1]!;
      if (before[i] === after[j]) row[j] = (nextRow[j + 1] ?? 0) + 1;
      else row[j] = Math.max(nextRow[j] ?? 0, row[j + 1] ?? 0);
    }}
  }}
  const ops: {op_t}[] = [];
  let i = 0, j = 0;
  while (i < m && j < n) {{
    if (before[i] === after[j]) {{
      ops.push({{ op: "keep", line: before[i] as string }});
      i++; j++;
    }} else if ((dp[i + 1]?.[j] ?? 0) >= (dp[i]?.[j + 1] ?? 0)) {{
      ops.push({{ op: "del", line: before[i] as string }});
      i++;
    }} else {{
      ops.push({{ op: "add", line: after[j] as string }});
      j++;
    }}
  }}
  while (i < m) ops.push({{ op: "del", line: before[i++] as string }});
  while (j < n) ops.push({{ op: "add", line: after[j++] as string }});
  return ops;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const ops = {fn_name}(["a", "b", "c"], ["a", "x", "c", "d"]);
const rebuilt = ops.filter((o) => o.op !== "del").map((o) => o.line);
assertEq(rebuilt, ["a", "x", "c", "d"]);
assertEq(ops.filter((o) => o.op === "keep").map((o) => o.line), ["a", "c"]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "hard", f"Implement LCS-based minimal diff `{fn_name}` emitting `keep`, `del`, and `add` operations.", api, code, test, idx))
        idx += 1

    # Archetype 2: Levenshtein edit distance (O(min(N,M)) space) (4 variants)
    for fn_name in ["levenshteinDist", "computeEditDistance", "stringEditDist", "minEditDistance"]:
        api = f"export function {fn_name}(a: string, b: string): number;"
        code = f"""
export function {fn_name}(a: string, b: string): number {{
  const ca = Array.from(a);
  const cb = Array.from(b);
  let prev = Array.from({{ length: cb.length + 1 }}, (_, j) => j);
  for (let i = 1; i <= ca.length; i++) {{
    const cur = new Array<number>(cb.length + 1).fill(0);
    cur[0] = i;
    for (let j = 1; j <= cb.length; j++) {{
      const cost = ca[i - 1] === cb[j - 1] ? 0 : 1;
      cur[j] = Math.min(
        (prev[j] ?? 0) + 1,
        (cur[j - 1] ?? 0) + 1,
        (prev[j - 1] ?? 0) + cost,
      );
    }}
    prev = cur;
  }}
  return prev[cb.length] ?? 0;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}("kitten", "sitting"), 3);
assertEq({fn_name}("", "abc"), 3);
assertEq({fn_name}("same", "same"), 0);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement codepoint-safe Levenshtein edit distance `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Apply diff edit script with strict context validation (4 variants)
    for op_t, fn_name in [
        ("PatchOp", "applyPatchOps"),
        ("DiffCommand", "applyEditScript"),
        ("LineEditOp", "applyStrictDiff"),
        ("DeltaStep", "replayDiffOps"),
    ]:
        api = f"export type {op_t} = {{ readonly op: 'keep'; readonly line: string }} | {{ readonly op: 'del'; readonly line: string }} | {{ readonly op: 'add'; readonly line: string }};\nexport function {fn_name}(original: readonly string[], ops: readonly {op_t}[]): {{ readonly ok: true; readonly lines: string[] }} | {{ readonly ok: false; readonly error: string }};"
        code = f"""
export type {op_t} =
  | {{ readonly op: "keep"; readonly line: string }}
  | {{ readonly op: "del"; readonly line: string }}
  | {{ readonly op: "add"; readonly line: string }};

export function {fn_name}(
  original: readonly string[],
  ops: readonly {op_t}[],
): {{ readonly ok: true; readonly lines: string[] }} | {{ readonly ok: false; readonly error: string }} {{
  const out: string[] = [];
  let cursor = 0;
  for (const step of ops) {{
    switch (step.op) {{
      case "add":
        out.push(step.line);
        break;
      case "keep": {{
        if (original[cursor] !== step.line) {{
          return {{ ok: false, error: `keep mismatch at line ${{cursor}}` }};
        }}
        out.push(step.line);
        cursor++;
        break;
      }}
      case "del": {{
        if (original[cursor] !== step.line) {{
          return {{ ok: false, error: `del mismatch at line ${{cursor}}` }};
        }}
        cursor++;
        break;
      }}
    }}
  }}
  if (cursor !== original.length) {{
    return {{ ok: false, error: `unconsumed trailing lines from ${{cursor}}` }};
  }}
  return {{ ok: true, lines: out }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["a", "b"], [{{ op: "keep", line: "a" }}, {{ op: "del", line: "b" }}, {{ op: "add", line: "c" }}]), {{ ok: true, lines: ["a", "c"] }});
assert(!{fn_name}(["a", "b"], [{{ op: "keep", line: "z" }}]).ok);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement strict diff applier `{fn_name}` verifying every `keep`/`del` line matches `original`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Three-way non-conflicting line merge (base, ours, theirs) (4 variants)
    for res_t, fn_name in [
        ("MergeResult", "threeWayLineMerge"),
        ("MergeOutcome", "mergeThreeVersions"),
        ("TriMergeRes", "mergeLines3Way"),
        ("BranchMerge", "combineThreeWay"),
    ]:
        api = f"export type {res_t} = {{ readonly ok: true; readonly lines: string[] }} | {{ readonly ok: false; readonly conflictAt: number }};\nexport function {fn_name}(base: readonly string[], ours: readonly string[], theirs: readonly string[]): {res_t};"
        code = f"""
export type {res_t} =
  | {{ readonly ok: true; readonly lines: string[] }}
  | {{ readonly ok: false; readonly conflictAt: number }};

export function {fn_name}(
  base: readonly string[],
  ours: readonly string[],
  theirs: readonly string[],
): {res_t} {{
  const len = Math.max(base.length, ours.length, theirs.length);
  const out: string[] = [];
  for (let i = 0; i < len; i++) {{
    const b = base[i];
    const o = ours[i];
    const t = theirs[i];
    if (o === t) {{
      if (o !== undefined) out.push(o);
    }} else if (o === b) {{
      if (t !== undefined) out.push(t);
    }} else if (t === b) {{
      if (o !== undefined) out.push(o);
    }} else {{
      return {{ ok: false, conflictAt: i }};
    }}
  }}
  return {{ ok: true, lines: out }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["a", "b", "c"], ["A", "b", "c"], ["a", "b", "C"]), {{ ok: true, lines: ["A", "b", "C"] }});
assertEq({fn_name}(["a", "b"], ["X", "b"], ["Y", "b"]), {{ ok: false, conflictAt: 0 }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement 3-way line merger `{fn_name}` detecting conflicting edits on the same line index.", api, code, test, idx))
        idx += 1

    # Archetype 5: Diff summary hunk builder with +/- counts (4 variants)
    for h_t, fn_name in [
        ("DiffHunk", "groupDiffHunks"),
        ("PatchBlock", "extractChangeBlocks"),
        ("ChangeRegion", "buildChangeHunks"),
        ("DeltaBlock", "chunkDiffChanges"),
    ]:
        api = f"export interface {h_t} {{ readonly startIndex: number; readonly removed: string[]; readonly added: string[]; }}\nexport function {fn_name}(ops: ReadonlyArray<{{ readonly op: 'keep' | 'del' | 'add'; readonly line: string }}>): {h_t}[];"
        code = f"""
export interface {h_t} {{
  readonly startIndex: number;
  readonly removed: string[];
  readonly added: string[];
}}

export function {fn_name}(
  ops: ReadonlyArray<{{ readonly op: "keep" | "del" | "add"; readonly line: string }}>,
): {h_t}[] {{
  const hunks: {h_t}[] = [];
  let cur: {{ startIndex: number; removed: string[]; added: string[] }} | null = null;
  let origLine = 0;
  for (const step of ops) {{
    if (step.op === "keep") {{
      if (cur !== null) {{
        hunks.push(cur);
        cur = null;
      }}
      origLine++;
    }} else {{
      if (cur === null) cur = {{ startIndex: origLine, removed: [], added: [] }};
      if (step.op === "del") {{
        cur.removed.push(step.line);
        origLine++;
      }} else {{
        cur.added.push(step.line);
      }}
    }}
  }}
  if (cur !== null) hunks.push(cur);
  return hunks;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const h = {fn_name}([
  {{ op: "keep", line: "a" }},
  {{ op: "del", line: "b" }},
  {{ op: "add", line: "B" }},
  {{ op: "keep", line: "c" }},
  {{ op: "add", line: "d" }},
]);
assertEq(h, [
  {{ startIndex: 1, removed: ["b"], added: ["B"] }},
  {{ startIndex: 3, removed: [], added: ["d"] }},
]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement `{fn_name}` grouping contiguous non-`keep` operations into `{h_t}` records.", api, code, test, idx))
        idx += 1

    # Archetype 6: Longest Common Subsequence length & string extractor (4 variants)
    for fn_name in ["longestCommonSubseq", "extractLcsString", "computeLcsTokens", "findLcsSeq"]:
        api = f"export function {fn_name}<T>(a: readonly T[], b: readonly T[]): T[];"
        code = f"""
export function {fn_name}<T>(a: readonly T[], b: readonly T[]): T[] {{
  const m = a.length, n = b.length;
  const dp: number[][] = Array.from({{ length: m + 1 }}, () => new Array<number>(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {{
    for (let j = n - 1; j >= 0; j--) {{
      const row = dp[i]!;
      const nxt = dp[i + 1]!;
      row[j] = Object.is(a[i], b[j]) ? (nxt[j + 1] ?? 0) + 1 : Math.max(nxt[j] ?? 0, row[j + 1] ?? 0);
    }}
  }}
  const out: T[] = [];
  let i = 0, j = 0;
  while (i < m && j < n) {{
    if (Object.is(a[i], b[j])) {{
      out.push(a[i] as T);
      i++; j++;
    }} else if ((dp[i + 1]?.[j] ?? 0) >= (dp[i]?.[j + 1] ?? 0)) {{
      i++;
    }} else {{
      j++;
    }}
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["a", "b", "c", "d", "f"], ["a", "c", "b", "c", "f"]), ["a", "b", "c", "f"]);
assertEq({fn_name}([], [1, 2]), []);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "train", "medium", f"Implement generic LCS sequence extractor `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


# ---------------------------------------------------------------------------
# Held-out VAL Parsers & DS Families (2 families x 18 = 36 val tasks)
# ---------------------------------------------------------------------------

def _build_val_topo_graph() -> list[TsSpec]:
    fam = "val_ds_topo_graph"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Kahn's topological sort with deterministic lexicographic tie-breaking
    for res_t, fn_name in [("TopoResult", "topoSortLex"), ("OrderOutcome", "kahnTopoOrder"), ("DagSortRes", "deterministicTopoSort")]:
        api = f"export type {res_t} = {{ readonly ok: true; readonly order: string[] }} | {{ readonly ok: false; readonly cycleNodes: string[] }};\nexport function {fn_name}(nodes: readonly string[], edges: ReadonlyArray<readonly [string, string]>): {res_t};"
        code = f"""
export type {res_t} =
  | {{ readonly ok: true; readonly order: string[] }}
  | {{ readonly ok: false; readonly cycleNodes: string[] }};

export function {fn_name}(
  nodes: readonly string[],
  edges: ReadonlyArray<readonly [string, string]>,
): {res_t} {{
  const indeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of nodes) {{
    indeg.set(n, 0);
    adj.set(n, []);
  }}
  for (const [u, v] of edges) {{
    if (!indeg.has(u)) {{ indeg.set(u, 0); adj.set(u, []); }}
    if (!indeg.has(v)) {{ indeg.set(v, 0); adj.set(v, []); }}
    adj.get(u)?.push(v);
    indeg.set(v, (indeg.get(v) ?? 0) + 1);
  }}
  const ready: string[] = [];
  for (const [n, d] of indeg.entries()) if (d === 0) ready.push(n);
  ready.sort();
  const order: string[] = [];
  while (ready.length > 0) {{
    const cur = ready.shift() as string;
    order.push(cur);
    for (const nxt of adj.get(cur) ?? []) {{
      const d = (indeg.get(nxt) ?? 1) - 1;
      indeg.set(nxt, d);
      if (d === 0) {{
        ready.push(nxt);
        ready.sort();
      }}
    }}
  }}
  if (order.length < indeg.size) {{
    const placed = new Set(order);
    const cycleNodes = [...indeg.keys()].filter((n) => !placed.has(n)).sort();
    return {{ ok: false, cycleNodes }};
  }}
  return {{ ok: true, order }};
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}(["c", "a", "b"], [["a", "c"], ["b", "c"]]), {{ ok: true, order: ["a", "b", "c"] }});
assertEq({fn_name}(["a", "b", "c"], [["a", "b"], ["b", "c"], ["c", "b"]]), {{ ok: false, cycleNodes: ["b", "c"] }});
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement lexicographically smallest Kahn's topological sort `{fn_name}` reporting remaining cycle nodes on failure.", api, code, test, idx))
        idx += 1

    # Archetype 2: Shortest unweighted path via BFS
    for fn_name in ["shortestGraphPath", "bfsShortestPath", "findMinHopPath"]:
        api = f"export function {fn_name}(adj: Readonly<Record<string, readonly string[]>>, start: string, goal: string): string[] | null;"
        code = f"""
export function {fn_name}(
  adj: Readonly<Record<string, readonly string[]>>,
  start: string,
  goal: string,
): string[] | null {{
  if (start === goal) return [start];
  const parent = new Map<string, string>();
  const visited = new Set<string>([start]);
  const queue: string[] = [start];
  let head = 0;
  while (head < queue.length) {{
    const cur = queue[head++] as string;
    for (const nxt of adj[cur] ?? []) {{
      if (visited.has(nxt)) continue;
      visited.add(nxt);
      parent.set(nxt, cur);
      if (nxt === goal) {{
        const path: string[] = [goal];
        let node: string | undefined = cur;
        while (node !== undefined) {{
          path.push(node);
          node = parent.get(node);
        }}
        return path.reverse();
      }}
      queue.push(nxt);
    }}
  }}
  return null;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const g = {{ a: ["b", "c"], b: ["d"], c: ["d", "e"], d: ["e"], e: [] }};
assertEq({fn_name}(g, "a", "e"), ["a", "c", "e"]);
assertEq({fn_name}(g, "e", "a"), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement BFS shortest-path finder `{fn_name}` returning the node path or `null` if unreachable.", api, code, test, idx))
        idx += 1

    # Archetype 3: Strongly Connected Components (Kosaraju)
    for fn_name in ["stronglyConnectedComponents", "findGraphSccs", "kosarajuSccs"]:
        api = f"export function {fn_name}(nodes: readonly string[], edges: ReadonlyArray<readonly [string, string]>): string[][];"
        code = f"""
export function {fn_name}(
  nodes: readonly string[],
  edges: ReadonlyArray<readonly [string, string]>,
): string[][] {{
  const adj = new Map<string, string[]>();
  const radj = new Map<string, string[]>();
  for (const n of nodes) {{ adj.set(n, []); radj.set(n, []); }}
  for (const [u, v] of edges) {{
    if (!adj.has(u)) {{ adj.set(u, []); radj.set(u, []); }}
    if (!adj.has(v)) {{ adj.set(v, []); radj.set(v, []); }}
    adj.get(u)?.push(v);
    radj.get(v)?.push(u);
  }}
  const visited = new Set<string>();
  const finish: string[] = [];
  const dfs1 = (u: string): void => {{
    visited.add(u);
    for (const v of adj.get(u) ?? []) if (!visited.has(v)) dfs1(v);
    finish.push(u);
  }};
  for (const n of [...adj.keys()].sort()) if (!visited.has(n)) dfs1(n);

  const seen2 = new Set<string>();
  const sccs: string[][] = [];
  const dfs2 = (u: string, comp: string[]): void => {{
    seen2.add(u);
    comp.push(u);
    for (const v of radj.get(u) ?? []) if (!seen2.has(v)) dfs2(v, comp);
  }};
  for (let i = finish.length - 1; i >= 0; i--) {{
    const u = finish[i] as string;
    if (!seen2.has(u)) {{
      const comp: string[] = [];
      dfs2(u, comp);
      comp.sort();
      sccs.push(comp);
    }}
  }}
  return sccs.sort((a, b) => (a[0] ?? "").localeCompare(b[0] ?? ""));
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
const sccs = {fn_name}(["a", "b", "c", "d"], [["a", "b"], ["b", "a"], ["b", "c"], ["c", "d"], ["d", "c"]]);
assertEq(sccs, [["a", "b"], ["c", "d"]]);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement Kosaraju's SCC algorithm `{fn_name}` returning sorted components sorted by their first node.", api, code, test, idx))
        idx += 1

    # Archetype 4: Directed cycle path finder
    for fn_name in ["findCyclePath", "detectGraphCycle", "extractDirectedCycle"]:
        api = f"export function {fn_name}(adj: Readonly<Record<string, readonly string[]>>): string[] | null;"
        code = f"""
export function {fn_name}(adj: Readonly<Record<string, readonly string[]>>): string[] | null {{
  const state = new Map<string, number>(); // 0=unvisited, 1=visiting, 2=done
  const stack: string[] = [];
  const dfs = (u: string): string[] | null => {{
    state.set(u, 1);
    stack.push(u);
    for (const v of adj[u] ?? []) {{
      const st = state.get(v) ?? 0;
      if (st === 1) {{
        const idx = stack.indexOf(v);
        return [...stack.slice(idx), v];
      }}
      if (st === 0) {{
        const hit = dfs(v);
        if (hit) return hit;
      }}
    }}
    stack.pop();
    state.set(u, 2);
    return null;
  }};
  for (const node of Object.keys(adj).sort()) {{
    if ((state.get(node) ?? 0) === 0) {{
      const res = dfs(node);
      if (res) return res;
    }}
  }}
  return null;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ a: ["b"], b: ["c"], c: ["a"] }}), ["a", "b", "c", "a"]);
assertEq({fn_name}({{ a: ["b"], b: ["c"], c: [] }}), null);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement directed cycle extractor `{fn_name}` returning `[start, ..., start]` or `null` if acyclic.", api, code, test, idx))
        idx += 1

    # Archetype 5: Transitive dependency closure (sorted reachable excluding self unless cyclic)
    for fn_name in ["transitiveClosure", "collectReachable", "expandDepClosure"]:
        api = f"export function {fn_name}(adj: Readonly<Record<string, readonly string[]>>, root: string): string[];"
        code = f"""
export function {fn_name}(adj: Readonly<Record<string, readonly string[]>>, root: string): string[] {{
  const visited = new Set<string>();
  const queue: string[] = [...(adj[root] ?? [])];
  while (queue.length > 0) {{
    const cur = queue.shift() as string;
    if (visited.has(cur)) continue;
    visited.add(cur);
    for (const nxt of adj[cur] ?? []) {{
      if (!visited.has(nxt)) queue.push(nxt);
    }}
  }}
  return [...visited].sort();
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}({{ a: ["b"], b: ["c", "d"], d: ["b"] }}, "a"), ["b", "c", "d"]);
assertEq({fn_name}({{ a: [] }}, "a"), []);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement cycle-safe reachable node collector `{fn_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 6: DAG critical-path (longest weighted path) calculator
    for node_t, fn_name in [("WeightedTask", "dagCriticalPath"), ("StageWeight", "longestDagDuration"), ("WorkUnit", "computeCriticalSpan")]:
        api = f"export interface {node_t} {{ readonly id: string; readonly duration: number; readonly deps: readonly string[]; }}\nexport function {fn_name}(tasks: readonly {node_t}[]): number;"
        code = f"""
export interface {node_t} {{
  readonly id: string;
  readonly duration: number;
  readonly deps: readonly string[];
}}

export function {fn_name}(tasks: readonly {node_t}[]): number {{
  const byId = new Map(tasks.map((t) => [t.id, t]));
  const memo = new Map<string, number>();
  const visiting = new Set<string>();
  const finishTime = (id: string): number => {{
    const cached = memo.get(id);
    if (cached !== undefined) return cached;
    if (visiting.has(id)) throw new Error("Cycle detected");
    const task = byId.get(id);
    if (!task) throw new Error(`Missing dep: ${{id}}`);
    visiting.add(id);
    let maxDep = 0;
    for (const d of task.deps) {{
      const ft = finishTime(d);
      if (ft > maxDep) maxDep = ft;
    }}
    visiting.delete(id);
    const total = maxDep + task.duration;
    memo.set(id, total);
    return total;
  }};
  let best = 0;
  for (const t of tasks) {{
    const ft = finishTime(t.id);
    if (ft > best) best = ft;
  }}
  return best;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([
  {{ id: "a", duration: 3, deps: [] }},
  {{ id: "b", duration: 5, deps: ["a"] }},
  {{ id: "c", duration: 2, deps: ["a"] }},
  {{ id: "d", duration: 4, deps: ["b", "c"] }},
]), 12);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement DAG critical-path length calculator `{fn_name}`.", api, code, test, idx))
        idx += 1

    return out


def _build_val_trie_index() -> list[TsSpec]:
    fam = "val_ds_trie_index"
    out: list[TsSpec] = []
    idx = 0

    # 6 archetypes x 3 variants = 18 held-out val tasks
    # Archetype 1: Prefix-autocomplete Trie with sorted suggestions & limit
    for cls_name in ["AutocompleteTrie", "PrefixWordIndex", "LexTrie"]:
        api = f"export class {cls_name} {{ insert(word: string): void; has(word: string): boolean; suggest(prefix: string, limit?: number): string[]; }}"
        code = f"""
interface TrieNode {{
  readonly children: Map<string, TrieNode>;
  end: boolean;
}}

export class {cls_name} {{
  private readonly root: TrieNode = {{ children: new Map(), end: false }};

  insert(word: string): void {{
    let cur = this.root;
    for (const ch of word) {{
      let next = cur.children.get(ch);
      if (!next) {{
        next = {{ children: new Map(), end: false }};
        cur.children.set(ch, next);
      }}
      cur = next;
    }}
    cur.end = true;
  }}

  has(word: string): boolean {{
    let cur = this.root;
    for (const ch of word) {{
      const next = cur.children.get(ch);
      if (!next) return false;
      cur = next;
    }}
    return cur.end;
  }}

  suggest(prefix: string, limit = Infinity): string[] {{
    let cur = this.root;
    for (const ch of prefix) {{
      const next = cur.children.get(ch);
      if (!next) return [];
      cur = next;
    }}
    const out: string[] = [];
    const dfs = (node: TrieNode, buf: string): void => {{
      if (out.length >= limit) return;
      if (node.end) out.push(buf);
      for (const ch of [...node.children.keys()].sort()) {{
        if (out.length >= limit) return;
        const child = node.children.get(ch);
        if (child) dfs(child, buf + ch);
      }}
    }};
    dfs(cur, prefix);
    return out;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const t = new {cls_name}();
for (const w of ["car", "card", "care", "cat", "dog"]) t.insert(w);
assert(t.has("care") && !t.has("ca"));
assertEq(t.suggest("car", 2), ["car", "card"]);
assertEq(t.suggest("z"), []);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement lexicographical prefix-autocomplete trie `{cls_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 2: Wildcard `.` dot-matching Trie
    for cls_name in ["WildcardTrie", "DotSearchTrie", "PatternWordTrie"]:
        api = f"export class {cls_name} {{ addWord(word: string): void; matches(pattern: string): boolean; }}"
        code = f"""
interface WNode {{
  readonly next: Map<string, WNode>;
  word: boolean;
}}

export class {cls_name} {{
  private readonly root: WNode = {{ next: new Map(), word: false }};

  addWord(word: string): void {{
    let cur = this.root;
    for (const ch of word) {{
      let child = cur.next.get(ch);
      if (!child) {{
        child = {{ next: new Map(), word: false }};
        cur.next.set(ch, child);
      }}
      cur = child;
    }}
    cur.word = true;
  }}

  matches(pattern: string): boolean {{
    const walk = (node: WNode, i: number): boolean => {{
      if (i === pattern.length) return node.word;
      const ch = pattern[i] as string;
      if (ch === ".") {{
        for (const child of node.next.values()) {{
          if (walk(child, i + 1)) return true;
        }}
        return false;
      }}
      const child = node.next.get(ch);
      return child ? walk(child, i + 1) : false;
    }};
    return walk(this.root, 0);
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const t = new {cls_name}();
t.addWord("bad"); t.addWord("dad"); t.addWord("mad");
assert(t.matches(".ad"));
assert(t.matches("b.."));
assert(!t.matches("b."));
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `.`-wildcard dictionary trie `{cls_name}`.", api, code, test, idx))
        idx += 1

    # Archetype 3: Longest-prefix path segment Trie router
    for cls_name in ["SegmentPrefixTrie", "LongestPathRouter", "PathTrieLookup"]:
        api = f"export class {cls_name}<T> {{ register(path: string, value: T): void; matchLongest(path: string): T | undefined; }}"
        code = f"""
interface SegNode<T> {{
  readonly children: Map<string, SegNode<T>>;
  hasVal: boolean;
  val: T | undefined;
}}

export class {cls_name}<T> {{
  private readonly root: SegNode<T> = {{ children: new Map(), hasVal: false, val: undefined }};

  private split(path: string): string[] {{
    return path.split("/").filter((s) => s.length > 0);
  }}

  register(path: string, value: T): void {{
    let cur = this.root;
    for (const seg of this.split(path)) {{
      let child = cur.children.get(seg);
      if (!child) {{
        child = {{ children: new Map(), hasVal: false, val: undefined }};
        cur.children.set(seg, child);
      }}
      cur = child;
    }}
    cur.hasVal = true;
    cur.val = value;
  }}

  matchLongest(path: string): T | undefined {{
    let cur: SegNode<T> | undefined = this.root;
    let best: T | undefined = cur.hasVal ? cur.val : undefined;
    for (const seg of this.split(path)) {{
      cur = cur.children.get(seg);
      if (!cur) break;
      if (cur.hasVal) best = cur.val;
    }}
    return best;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const r = new {cls_name}<string>();
r.register("/", "root");
r.register("/api", "api");
r.register("/api/v2/users", "users");
assertEq(r.matchLongest("/api/v2/users/42"), "users");
assertEq(r.matchLongest("/api/v1/items"), "api");
assertEq(r.matchLongest("/health"), "root");
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement segment-level longest-prefix router trie `{cls_name}<T>`.", api, code, test, idx))
        idx += 1

    # Archetype 4: Generic Binary MinHeap with custom comparator
    for cls_name in ["BinaryMinHeap", "PriorityMinHeap", "ComparatorHeap"]:
        api = f"export class {cls_name}<T> {{ constructor(compare: (a: T, b: T) => number); push(item: T): void; pop(): T | undefined; peek(): T | undefined; readonly size: number; }}"
        code = f"""
export class {cls_name}<T> {{
  private readonly data: T[] = [];
  private readonly compare: (a: T, b: T) => number;

  constructor(compare: (a: T, b: T) => number) {{
    this.compare = compare;
  }}

  get size(): number {{ return this.data.length; }}
  peek(): T | undefined {{ return this.data[0]; }}

  push(item: T): void {{
    this.data.push(item);
    let i = this.data.length - 1;
    while (i > 0) {{
      const p = (i - 1) >> 1;
      if (this.compare(this.data[i] as T, this.data[p] as T) < 0) {{
        const tmp = this.data[i] as T;
        this.data[i] = this.data[p] as T;
        this.data[p] = tmp;
        i = p;
      }} else break;
    }}
  }}

  pop(): T | undefined {{
    if (this.data.length === 0) return undefined;
    const top = this.data[0] as T;
    const last = this.data.pop() as T;
    if (this.data.length > 0) {{
      this.data[0] = last;
      let i = 0;
      const n = this.data.length;
      while (true) {{
        const l = 2 * i + 1;
        const r = 2 * i + 2;
        let smallest = i;
        if (l < n && this.compare(this.data[l] as T, this.data[smallest] as T) < 0) smallest = l;
        if (r < n && this.compare(this.data[r] as T, this.data[smallest] as T) < 0) smallest = r;
        if (smallest === i) break;
        const tmp = this.data[i] as T;
        this.data[i] = this.data[smallest] as T;
        this.data[smallest] = tmp;
        i = smallest;
      }}
    }}
    return top;
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const h = new {cls_name}<number>((a, b) => a - b);
for (const x of [5, 1, 9, 3, 2]) h.push(x);
const out: number[] = [];
while (h.size > 0) out.push(h.pop()!);
assertEq(out, [1, 2, 3, 5, 9]);
assertEq(h.pop(), undefined);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "hard", f"Implement generic binary heap `{cls_name}<T>` with O(log n) `push`/`pop` and `noUncheckedIndexedAccess` safety.", api, code, test, idx))
        idx += 1

    # Archetype 5: Indexed updatable priority queue (`setPriority(key, score)`, `popMin()`)
    for cls_name in ["IndexedMinQueue", "UpdatablePriorityQ", "KeyedMinHeap"]:
        api = f"export class {cls_name} {{ setPriority(key: string, priority: number): void; popMin(): {{ readonly key: string; readonly priority: number }} | undefined; readonly size: number; }}"
        code = f"""
export class {cls_name} {{
  private readonly scores = new Map<string, number>();

  get size(): number {{ return this.scores.size; }}

  setPriority(key: string, priority: number): void {{
    this.scores.set(key, priority);
  }}

  popMin(): {{ readonly key: string; readonly priority: number }} | undefined {{
    let bestKey: string | undefined;
    let bestPrio = Infinity;
    for (const [k, p] of this.scores.entries()) {{
      if (bestKey === undefined || p < bestPrio || (p === bestPrio && k < bestKey)) {{
        bestKey = k;
        bestPrio = p;
      }}
    }}
    if (bestKey === undefined) return undefined;
    this.scores.delete(bestKey);
    return {{ key: bestKey, priority: bestPrio }};
  }}
}}
"""
        test = f"""
import {{ {cls_name} }} from "./solution.js";
const pq = new {cls_name}();
pq.setPriority("b", 10);
pq.setPriority("a", 5);
pq.setPriority("b", 2);
assertEq(pq.popMin(), {{ key: "b", priority: 2 }});
assertEq(pq.popMin(), {{ key: "a", priority: 5 }});
assertEq(pq.popMin(), undefined);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement updatable keyed priority queue `{cls_name}` with lexicographic tie-breaking.", api, code, test, idx))
        idx += 1

    # Archetype 6: K-way sorted array merger
    for fn_name in ["mergeKSortedArrays", "kWayMergeAsc", "combineSortedLists"]:
        api = f"export function {fn_name}(lists: readonly (readonly number[])[]): number[];"
        code = f"""
export function {fn_name}(lists: readonly (readonly number[])[]): number[] {{
  const cursors = lists.map(() => 0);
  const out: number[] = [];
  while (true) {{
    let bestList = -1;
    let bestVal = Infinity;
    for (let i = 0; i < lists.length; i++) {{
      const idx = cursors[i] ?? 0;
      const val = lists[i]?.[idx];
      if (val !== undefined && val < bestVal) {{
        bestVal = val;
        bestList = i;
      }}
    }}
    if (bestList < 0) break;
    out.push(bestVal);
    cursors[bestList] = (cursors[bestList] ?? 0) + 1;
  }}
  return out;
}}
"""
        test = f"""
import {{ {fn_name} }} from "./solution.js";
assertEq({fn_name}([[1, 4, 9], [], [2, 4, 5], [0, 7]]), [0, 1, 2, 4, 4, 5, 7, 9]);
assertEq({fn_name}([]), []);
"""
        out.append(_spec(f"{fam}_{idx:02d}", fam, "val", "medium", f"Implement `{fn_name}` merging K ascending number arrays under `noUncheckedIndexedAccess`.", api, code, test, idx))
        idx += 1

    return out


def build_parsers_ds_specs() -> list[TsSpec]:
    specs: list[TsSpec] = []
    specs.extend(_build_csv_tsv())
    specs.extend(_build_ini_dotenv())
    specs.extend(_build_semver_version())
    specs.extend(_build_cron_duration())
    specs.extend(_build_glob_pattern())
    specs.extend(_build_lru_cache())
    specs.extend(_build_interval_ops())
    specs.extend(_build_diff_lcs())
    specs.extend(_build_val_topo_graph())
    specs.extend(_build_val_trie_index())
    return specs
