"""Generate strict TypeScript repair tasks. --skip-verify audits in memory only."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))

# Independent consumer oracles for "Ab3", "", and "xy". Policies change the
# observable operation, including whether empty input produces empty output.
POLICIES = {
    "reverse": ('[...s].reverse().join("")', "3bA", "", "yx"),
    "length": ("String(s.length)", "3", "0", "2"),
    "upper": ("s.toUpperCase()", "AB3", "", "XY"),
    "lower": ("s.toLowerCase()", "ab3", "", "xy"),
    "rotate": ("s.slice(1) + s.slice(0, 1)", "b3A", "", "yx"),
    "mirror": ('s + [...s].reverse().join("")', "Ab33bA", "", "xyyx"),
    "initial": ('s.at(0) ?? "-"', "A", "-", "x"),
    "terminal": ('s.at(-1) ?? "."', "3", ".", "y"),
    "hex": ('Array.from(s, c => c.charCodeAt(0).toString(16)).join("")', "416233", "", "7879"),
    "mask": ('"*".repeat(s.length)', "***", "", "**"),
    "spaced": ('[...s].join(" ")', "A b 3", "", "x y"),
    "padded": ('s.padStart(4, "0")', "0Ab3", "0000", "00xy"),
    "quoted": ("JSON.stringify(s)", '"Ab3"', '""', '"xy"'),
    "framed": ('"[" + s + "]"', "[Ab3]", "[]", "[xy]"),
    "suffix": ("s.slice(-2)", "b3", "", "xy"),
    "double": ("s.repeat(2)", "Ab3Ab3", "", "xyxy"),
    "digits": ('s.replace(/[^0-9]/g, "")', "3", "", ""),
    "even": ('[...s].filter((_, i) => i % 2 === 0).join("")', "A3", "", "x"),
    "checksum": ("String([...s].reduce((n,c) => n + c.charCodeAt(0), 0))", "214", "0", "241"),
    "toggle": ('[...s].map(c => c === c.toLowerCase() ? c.toUpperCase() : c.toLowerCase()).join("")', "aB3", "", "XY"),
}
QUOTAS = dict(nullability=280, guards_overloads=280, generics=150,
              async_errors=110, discriminated_unions=100, advanced_types=80)


def variants(family, category, goal, source, checks, *, module=None, count=20):
    """Inline [[correct =>> faulty]] spans keep edits local to the defect."""
    for policy, (expression, sample, empty, other) in list(POLICIES.items())[:count]:
        name = family + policy.title()
        entry = "entry" if module else "solution"
        codec = f"function encode(s: string): string {{ return {expression}; }}\n"
        tests = (
            'import test from "node:test";\n'
            'import { deepStrictEqual as eq } from "node:assert/strict";\n'
            f'import {{ {name} as f }} from "./{entry}.js";\n'
            f'test("{family} / {policy}", async () => {{\n  '
            + checks.replace("§", json.dumps(sample)).replace("ø", json.dumps(empty))
            .replace("µ", json.dumps(other)).replace("; ", ";\n  ") + "\n});\n"
        )
        def render(template, side):
            code = re.sub(r"\[\[(.*?) =>> (.*?)\]\](?!\])", lambda m: m[side], template, flags=re.S)
            return code.replace("@", name).strip() + "\n"

        row = dict(task_id=f"ts_v2_{family}_{policy}", family_id=family,
                   category=category, error_code="", description=(
                       f"Repair {name}. {goal} Keep the exported API compatible with the tests and preserve the {policy} encoding."
                   ), test_code=tests, license="Apache-2.0")
        if module:
            def project(side):
                return {"src/entry.ts": render(source, side),
                        f"src/{module[0]}.ts": "export " + codec + render(module[1], side)}
            row.update(broken_files=project(2), reference_files=project(1),
                       source="parametric_train_ts_multifile_v2")
        else:
            row.update(broken_code=codec + render(source, 2),
                       reference_solution=codec + render(source, 1),
                       extra_files={}, turn1_mistake="", source="parametric_train_ts_v2")
            if category == "advanced_types":
                row["tsconfig_overrides"] = {"exactOptionalPropertyTypes": True}
        yield row


def build_single_candidates():
    rows = []

    def add(family, goal, code, tests, count=20):
        rows.extend(variants(family, category, goal, code, tests, count=count))

    category = "nullability"
    add("offsetToken", "Encode the token at a signed offset, returning null outside the sequence.",
        '''export function @(xs: readonly string[], i: number): string|null {
  const token = xs.at(i);
  return [[token === undefined ? null : encode(token) =>> encode(token)]];
}''', 'eq(f([],0),null); eq(f(["Ab3",""],-1),ø); eq(f(["Ab3"],0),§); eq(f(["xy"],1),null)')
    add("captureAlias", "Encode the optional alias after a colon. Distinguish omission from an empty alias.",
        r'''export function @(line:string): string|null {
  const m = /^\w+(?::(\w*))?$/.exec(line);
  [[const alias = m?.[1];
  return alias === undefined ? null : encode(alias); =>> return encode(m[1]);]]
}''', 'eq(f("x:"),ø); eq(f("x"),null); eq(f(":bad"),null); eq(f("x:Ab3"),§)')
    add("scanBraces", "Encode every non-nested brace capture, preserving empty captures.",
        r'''export function @(line:string): string[] {
  const out:string[] = [];
  for (const m of line.matchAll(/\{([^{}]*)\}/g)) {
    [[if (m[1] !== undefined) out.push(encode(m[1])); =>> out.push(encode(m[1]));]]
  }
  return out;
}''', 'eq(f("x{}-{Ab3}{xy}"),[ø,§,µ]); eq(f("{"),[]); eq(f(""),[])')
    add("cachedStamp", "Read the cache once. Compute a replacement only on a miss, then encode.",
        '''export function @(read:()=>string|undefined, make:()=>string): string {
  return encode([[read() ?? make() =>> read() ? read() : make()]]);
}''', '''let reads=0, calls=0; const make=()=>{ calls++; return "xy" };
eq(f(()=>++reads===1 ? "Ab3":undefined, make),§); eq(reads,1);
eq(f(()=>"",make),ø); eq(calls,0); eq(f(()=>undefined,make),µ); eq(calls,1)''')
    add("freezeCaption", "Snapshot the optional caption before returning a deferred encoder.",
        '''export function @(box:{caption?:string}): ()=>string|null {
  [[const c=box.caption;
  return () => c===undefined ? null : encode(c); =>> if (box.caption===undefined) return ()=>null;
  return ()=>encode(box.caption);]]
}''', 'const b={caption:"Ab3"}; const read=f(b); b.caption="xy"; eq(read(),§); eq(f({})(),null); eq(f({caption:""})(),ø)')
    add("inheritLabel", "Encode the nearest defined label in a parent chain.",
        '''interface Branch { label?:string|null; parent?:Branch }
export function @(b:Branch|undefined):string|null {
  while (b) {
    if ([[b.label!=null =>> b.label]]) return encode(b.label);
    b=b.parent;
  }
  return null;
}''', 'eq(f({label:"",parent:{label:"Ab3"}}),ø); eq(f({label:null,parent:{label:"Ab3"}}),§); eq(f({}),null)')
    add("firstEnabled", "Encode the first enabled row's text, or return null.",
        '''export function @(rows:readonly {enabled:boolean;text:string}[]):string|null {
  const hit=rows.find(r=>r.enabled);
  return [[hit ? encode(hit.text) : null =>> encode(hit.text)]];
}''', 'eq(f([]),null); eq(f([{enabled:false,text:"xy"}]),null); eq(f([{enabled:true,text:""},{enabled:true,text:"xy"}]),ø); eq(f([{enabled:true,text:"Ab3"}]),§)')
    add("directorySlot", "Use the stored index to encode a directory entry. Zero is a valid slot.",
        '''export function @(index:ReadonlyMap<string,number>, names:string[], key:string):string|null {
  const i=index.get(key);
  [[const s=i===undefined ? undefined : names[i];
  return s===undefined ? null : encode(s); =>> return i ? encode(names[i]) : null;]]
}''', 'const m=new Map([["a",0],["b",2]]); eq(f(m,["Ab3"],"a"),§); eq(f(m,[""],"a"),ø); eq(f(m,[],"b"),null); eq(f(m,["xy"],"z"),null)')
    add("pullCursor", "Consume one iterator item and encode it, preserving exhaustion as null.",
        '''export function @(it:Iterator<string,void>):string|null {
  const item=it.next();
  return [[item.done ? null : encode(item.value) =>> encode(item.value)]];
}''', 'const it=["","Ab3"].values(); eq(f(it),ø); eq(f(it),§); eq(f(it),null)')
    add("spliceTicket", "Remove and encode exactly the requested nonnegative position.",
        '''export function @(q:string[],i:number):string|null {
  [[if(i<0) return null;
  const [s]=q.splice(i,1);
  return s===undefined ? null : encode(s); =>> return encode(q.splice(i,1)[0]);]]
}''', 'const q=["Ab3",""]; eq(f(q,-1),null); eq(f(q,1),ø); eq(q,["Ab3"]); eq(f(q,0),§); eq(f(q,0),null)')
    add("optionalPrinter", "Call the optional printer once with the encoded text and preserve false.",
        '''export function @(s:string, opts?:{print?:(x:string)=>boolean}):boolean|null {
  return [[opts?.print?.(encode(s)) ?? null =>> opts.print(encode(s)) || null]];
}''', 'let n=0; eq(f("Ab3",{print:x=>{ n++; eq(x,§); return false }}),false); eq(n,1); eq(f("",{}),null); eq(f("xy"),null)')
    add("weakCaption", "Look up a weak key once and encode its nullable caption.",
        '''export function @(m:WeakMap<object,{title:string|null}>, key:object):string|null {
  [[const t=m.get(key)?.title;
  return t==null ? null : encode(t); =>> return m.get(key)?.title != null ? encode(m.get(key).title) : null;]]
}''', 'const k={}; const m=new WeakMap<object,{title:string|null}>(); eq(f(m,k),null); m.set(k,{title:null}); eq(f(m,k),null); m.set(k,{title:""}); eq(f(m,k),ø); m.set(k,{title:"Ab3"}); eq(f(m,k),§)')
    add("pathSegment", "Encode the segment immediately following the first marker.",
        '''export function @(path:string):string|null {
  const parts=path.split("/");
  const i=parts.indexOf("ref");
  [[const s=i<0 ? undefined : parts[i+1];
  return s===undefined ? null : encode(s); =>> return encode(parts[i+1]);]]
}''', 'eq(f("ref/Ab3"),§); eq(f("x/ref/"),ø); eq(f("ref"),null); eq(f("xy"),null)')
    add("sparseLabels", "Return positions and encodings of populated slots, skipping holes and null.",
        '''export function @(xs:(string|null)[]):[number,string][] {
  const out:[number,string][]=[];
  for(let i=0;i<xs.length;i++){
    const v=xs[i];
    if([[v!=null =>> v!==null]]) out.push([i,encode(v)]);
  }
  return out;
}''', 'const a:(string|null)[]=[]; a[2]=""; a[3]=null; a[4]="Ab3"; eq(f(a),[[2,ø],[4,§]]); eq(f([]),[])')
    category = "guards_overloads"
    invalid = 'eq(f(null),null); eq(f(false),null); eq(f(0),null); eq(f({}),null); '
    guard_cases = invalid + 'eq(f({text:7}),null); eq(f({text:""}),ø); eq(f({text:"Ab3"}),§)'
    add("ownCaption", "Accept only an own string text field, including the empty string.",
        '''export function @(x:unknown):string|null {
  if(!x || typeof x!=="object" || !("text" in x)) return null;
  return [[Object.hasOwn(x,"text") && typeof x.text==="string" ? encode(x.text) : null =>> encode(x.text)]];
}''', guard_cases+'; eq(f(Object.create({text:"xy"})),null)')
    add("pairProof", "Recognize exactly a string and a boolean. Encode the first member even when the flag is false.",
        '''function pair(x:unknown):x is [string,boolean] {
  return Array.isArray(x) [[&& x.length===2 && typeof x[0]==="string" && typeof x[1]==="boolean" =>> && !!x[0] ]];
}
export function @(x:unknown):string|null { return pair(x)?encode(x[0]):null; }''',
        invalid+'eq(f(["",false]),ø); eq(f(["Ab3",true]),§); eq(f([1,false]),null); eq(f(["xy",0]),null); eq(f(["xy",true,1]),null)')
    add("literalQueue", "Encode allowed queue tokens in order and retain duplicates. Narrow to the literal tuple's members.",
        '''const allowed=["Ab3","xy",""] as const;
type Token=typeof allowed[number];
export function @(xs:unknown[]):string[] {
  const tokens=xs.filter((x):x is Token=>[[allowed.some(t=>t===x) =>> allowed.includes(x)]]);
  return tokens.map(encode);
}''', 'eq(f([0,null,false,"","Ab3","bad","xy",""]),[ø,§,µ,ø]); eq(f([]),[])')
    add("routeTuple", "For an allowed prefix followed by a slash encode the entire remaining tail.",
        '''const prefixes=["in","out"] as const;
export function @(x:unknown):string|null {
  if(typeof x!=="string") return null;
  const [head,...rest]=x.split("/");
  return [[rest.length>0 && prefixes.some(p=>p===head) =>> prefixes.includes(head)]] ? encode(rest.join("/")) : null;
}''', invalid+'eq(f("out/"),ø); eq(f("in/Ab3"),§); eq(f("in"),null); eq(f("bad/xy"),null)')
    add("deferPacket", "Overload direct packets and factories. Invoke a factory exactly once.",
        '''type Packet={text:string};
export function @(p:Packet):string;
export function @(p:()=>Packet):string;
export function @(p:Packet|(()=>Packet)):string {
  return encode([[(typeof p==="function" ? p() : p).text =>> p.text]]);
}''', 'let n=0; const a:string=f(()=>{ n++; return {text:"Ab3"} }); eq(a,§); eq(n,1); eq(f({text:""}),ø)')
    add("renderChoice", "Return encoded text immediately or pass it to the supplied sink and return its boolean.",
        '''export function @(s:string):string;
export function @(s:string, sink:(x:string)=>boolean):boolean;
export function @(s:string, sink?:(x:string)=>boolean):string|boolean {
  return [[sink ? sink(encode(s)) : encode(s) =>> sink?.(encode(s)) || encode(s)]];
}''', 'let n=0; const a:string=f(""); const b:boolean=f("Ab3",x=>{ n++; eq(x,§); return false }); eq(a,ø); eq(b,false); eq(n,1)')
    add("wireBranch", "Encode inline text or the result of reading the supplied byte offset.",
        '''type Wire={inline:string}|{offset:number; read:(i:number)=>string};
export function @(w:Wire):string {
  return encode([["inline" in w ? w.inline : w.read(w.offset) =>> w.inline || w.read(w.offset)]]);
}''', 'eq(f({inline:""}),ø); let n=0; eq(f({offset:0,read:i=>{ n++; eq(i,0); return "Ab3" }}),§); eq(n,1)')
    add("boxedText", "Support primitive and boxed strings only.",
        '''export function @(x:unknown):string|null {
  if(typeof x==="string") return encode(x);
  return [[x instanceof String ? encode(x.valueOf()) : null =>> encode(String(x))]];
}''', invalid+'eq(f(new String("Ab3")),§); eq(f(""),ø); eq(f(new Number(1)),null)')
    add("validEnvelope", "Assert a nested payload with string text and a boolean ack before encoding.",
        '''function prove(x:unknown):asserts x is {body:{text:string};ack:boolean} {
  if(!x || typeof x!=="object" || !("body" in x) [[|| !x.body || typeof x.body!=="object" ||
     !("text" in x.body) || typeof x.body.text!=="string" ||
     !("ack" in x) || typeof x.ack!=="boolean" =>> || !x.body]]) throw new Error("invalid");
}
export function @(x:unknown):string|null {
  try { prove(x); return encode(x.body.text); } catch { return null; }
}''', invalid+'eq(f({body:{text:1},ack:true}),null); eq(f({body:{text:"xy"}}),null); eq(f({body:{text:""},ack:false}),ø); eq(f({body:{text:"Ab3"},ack:true}),§)')
    add("mapProof", "Only encode string values of actual Maps under the numeric key zero.",
        '''export function @(x:unknown):string|null {
  if(!(x instanceof Map)) return null;
  const v:unknown=x.get(0);
  return [[typeof v==="string" ? encode(v) : null =>> encode(v)]];
}''', invalid+'eq(f(new Map([[0,1]])),null); eq(f(new Map([[0,""]])),ø); eq(f(new Map([[0,"Ab3"]])),§); eq(f(new Map()),null)')
    add("descriptorText", "Encode a string data descriptor without executing getters.",
        '''export function @(x:unknown):string|null {
  if(typeof x!=="object" || x===null) return null;
  const v:unknown=[[Object.getOwnPropertyDescriptor(x,"text")?.value =>> "text" in x ? x.text : undefined]];
  return typeof v==="string" ? encode(v) : null;
}''', guard_cases+'; let n=0; eq(f({get text(){ n++; return "xy" }}),null); eq(n,0)')
    add("supplierProof", "Invoke unknown callable input once and validate its result as text.",
        '''export function @(x:unknown):string|null {
  if(typeof x!=="function") return null;
  const v:unknown=x();
  return [[typeof v==="string" ? encode(v) : null =>> encode(v)]];
}''', invalid+'let n=0; eq(f(()=>{ n++; return "Ab3" }),§); eq(n,1); eq(f(()=>""),ø); eq(f(()=>0),null); eq(f("xy"),null)')
    add("indexedProof", "Accept an object only if its cursor is a nonnegative integer indexing a string in items.",
        '''export function @(x:unknown):string|null {
  if(!x || typeof x!=="object" || !("items" in x) || !Array.isArray(x.items) || !("cursor" in x)) return null;
  const i=x.cursor;
  [[if(typeof i!=="number" || !Number.isInteger(i) || i<0) return null; =>> if(!i) return null;]]
  const v:unknown=x.items[i];
  return typeof v==="string"?encode(v):null;
}''', invalid+'eq(f({items:["Ab3"],cursor:0}),§); eq(f({items:[0,""],cursor:1}),ø); eq(f({items:[1],cursor:0}),null); eq(f({items:["xy"],cursor:"0"}),null)')
    add("splitProof", "Retain encoded text from valid records and count rejected elements.",
        '''function valid(x:unknown):x is {text:string} {
  return typeof x==="object" && x!==null && "text" in x [[&& typeof x.text==="string" =>> && !!x.text]];
}
export function @(xs:unknown[]):[string[],number] {
  const good=xs.filter(valid);
  return [good.map(g=>encode(g.text)),xs.length-good.length];
}''', 'eq(f([null,0,false,{}, {text:0},{text:""},{text:"Ab3"}]),[[ø,§],5]); eq(f([]),[[],0])')

    category = "generics"
    add("rewriteField", "Write the callback result back under the same key and encode its display value.",
        '''export function @<T, K extends keyof T>(obj:T, k:K, edit:(v:T[K])=>[[T[K] =>> unknown]], show:(v:T[K])=>string):string {
  obj[k]=edit(obj[k]);
  return encode(show(obj[k]));
}''', 'const a={n:0,b:false}; eq(f(a,"n",v=>v+1,v=>v===1?"Ab3":""),§); eq(a.n,1); eq(f(a,"b",v=>!v,v=>v?"":"xy"),ø); eq(a.b,true)')
    add("swapColumn", "Exchange one field across two rows and encode the new left value.",
        '''export function @<T, K [[extends keyof T =>> extends string]]>(a:T,b:T,k:K,show:(v:T[K])=>string):string {
  [a[k],b[k]]=[b[k],a[k]];
  return encode(show(a[k]));
}''', 'const a={s:"",id:0}, b={s:"Ab3",id:1}; eq(f(a,b,"s",v=>v),§); eq(a,{s:"Ab3",id:0}); eq(b.s,""); eq(f(a,b,"s",v=>v),ø)')
    add("flagOutput", "Return a singleton tuple only when requested. Preserve literal-dependent result types.",
        '''type Packed<B extends boolean>=B extends true?[string]:string;
export function @<B extends boolean>(s:string,b:B):Packed<B>;
export function @(s:string,b:boolean):[[string|[string] =>> string]] {
  return b?[encode(s)]:encode(s);
}''', 'const t:[string]=f("Ab3",true); const s:string=f("",false); eq(t,[§]); eq(s,ø)')
    add("nullLift", "Pass through null and encode all strings with a conditional return type.",
        '''type Lift<T>=T extends null?null:string;
export function @<T extends string|null>(v:T):Lift<T>;
export function @(v:string|null):string|null {
  return [[v===null ? null : encode(v) =>> encode(v)]];
}''', 'const n:null=f(null); const s:string=f(""); eq(n,null); eq(s,ø); eq(f("Ab3"),§)')
    add("variadicPrint", "Forward the precise argument tuple to a formatter before encoding.",
        '''export function @<A extends unknown[]>(print:(...a:A)=>string,...args:[[A =>> unknown[]]]):string {
  return encode(print(...args));
}''', 'eq(f((n:number,b:boolean)=>n===0&&!b?"Ab3":"xy",0,false),§); eq(f(()=>""),ø)')
    add("promoteSlot", "Move an entry out of a partial record after encoding it. Leave missing keys alone.",
        '''export function @<K extends PropertyKey>(r:Partial<Record<K,string>>, k:K):string|null {
  const v=r[k];
  [[if(v===undefined) return null; =>> if(v===null) return null;]]
  const text=encode(v);
  delete r[k];
  return text;
}''', 'const r:{0?:string; a?:string}={0:"",a:"Ab3"}; eq(f(r,0),ø); eq(f(r,0),null); eq(f(r,"a"),§); eq(r,{})')
    add("bindReceiver", "Preserve the method receiver and input when constructing a reusable encoder.",
        '''export function @<T,A>(owner:T, fn:(this:T,v:A)=>string):(v:A)=>string {
  return v=>encode([[fn.call(owner,v) =>> fn(v)]]);
}''', 'const g=f({text:"Ab3"},function(this:{text:string},b:boolean){ return b?this.text:"" }); eq(g(false),ø); eq(g(true),§)')
    add("factoryKind", "Construct a fresh printable instance from its exact constructor tuple.",
        '''export function @<A extends unknown[],T [[extends {print():string} =>> extends object]]>(C:new(...a:A)=>T,...args:A):[T,string] {
  const item=new C(...args);
  return [item,encode(item.print())];
}''', 'class C { constructor(readonly s:string){} print(){return this.s} }; const [c,v]=f(C,"Ab3"); eq(c instanceof C,true); eq(c.s,"Ab3"); eq(v,§); eq(f(C,"")[1],ø)',10)
    category = "async_errors"
    add("recoverNote", "Encode the string note of a thrown object. Otherwise invoke the lazy recovery once.",
        '''export async function @(work:()=>Promise<string>, recover:()=>string):Promise<string> {
  try { return encode(await work()); }
  catch(e) {
    return encode([[e && typeof e==="object" && "note" in e && typeof e.note==="string" ? e.note : recover() =>> e.note || recover()]]);
  }
}''', '''let n=0; const alt=()=>{ n++; return "xy" };
eq(await f(async()=>"Ab3",alt),§); eq(await f(async()=>{throw {note:""}},alt),ø); eq(n,0);
for(const e of [null,0,false,{},{note:7}]) { eq(await f(async()=>{throw e},alt),µ) }; eq(n,5)''')
    add("rejectTrace", "Encode only Error messages from settled rejections with their original indices.",
        '''export async function @(jobs:Promise<unknown>[]):Promise<[number,string][]> {
  const out:[number,string][]=[];
  for(const [i,r] of (await Promise.allSettled(jobs)).entries()){
    [[if(r.status==="rejected" && r.reason instanceof Error) =>> if(r.reason)]] out.push([i,encode(r.reason.message)]);
  }
  return out;
}''', 'eq(await f([Promise.resolve(false),Promise.reject(null),Promise.reject(new Error("")),Promise.reject({message:1}),Promise.reject(new Error("Ab3"))]),[[2,ø],[4,§]]); eq(await f([]),[])')
    add("settledBarrier", "Encode the fulfilled prefix only, stopping at the first rejected position.",
        '''export async function @(jobs:Promise<string>[]):Promise<string[]> {
  const out:string[]=[];
  for(const r of await Promise.allSettled(jobs)){
    [[if(r.status==="rejected") break; =>> if(!r) break;]]
    out.push(encode(r.value));
  }
  return out;
}''', 'eq(await f([Promise.resolve(""),Promise.resolve("Ab3"),Promise.reject(false),Promise.resolve("xy")]),[ø,§]); eq(await f([Promise.reject(0)]),[])')
    add("rethrowForeign", "Convert only rejected strings to encodings. Propagate all other reasons unchanged.",
        '''export function @(p:Promise<void>):Promise<string|null> {
  return p.then(()=>null, (reason:unknown)=>{
    [[if(typeof reason!=="string") throw reason; =>> if(!reason) throw reason;]]
    return encode(reason);
  });
}''', '''eq(await f(Promise.resolve()),null); eq(await f(Promise.reject("")),ø); eq(await f(Promise.reject("Ab3")),§);
for(const e of [false,null,0,{message:1}]) { const r=await f(Promise.reject(e)).then(()=>false,(v:unknown)=>v===e); eq(r,true) }''')
    add("rollbackReceipt", "On failure await rollback exactly once before encoding its receipt. Preserve success as null.",
        '''export async function @(save:()=>Promise<void>,undo:(reason:unknown)=>Promise<string>):Promise<string|null> {
  try { await save(); return null; }
  catch(e){ return encode([[await undo(e) =>> undo(e)]]); }
}''', '''let n=0; const undo=async(e:unknown)=>{ n++; return e===false?"":"Ab3" };
eq(await f(async()=>{},undo),null); eq(n,0); eq(await f(async()=>{throw false},undo),ø); eq(await f(async()=>{throw null},undo),§); eq(n,2)''')
    add("aggregateNotes", "Encode string members of AggregateError only. Ignore non-aggregate errors.",
        '''export async function @(p:Promise<void>):Promise<string[]> {
  try { await p; return []; }
  catch(e) {
    [[if(!(e instanceof AggregateError)) return []; =>> if(!e) return [];]]
    return e.errors.filter((v:unknown):v is string=>typeof v==="string").map(encode);
  }
}''', 'eq(await f(Promise.reject(new AggregateError([false,0,null,"","Ab3"]))),[ø,§]); eq(await f(Promise.reject({errors:["xy"]})),[]); eq(await f(Promise.resolve()),[])',10)

    category = "discriminated_unions"
    # The missing arm leaves a non-never value at the exhaustiveness check.
    add("editTape", "Execute append, erase and reset edits in order before encoding. Keep the never check.",
        '''type Edit={op:"append";s:string}|{op:"erase";n:number}|{op:"reset"};
export function @(edits:Edit[]):string {
  let s="";
  for(const e of edits){
    switch(e.op){
      case "append": s+=e.s; break;
      case "erase": s=s.slice(0,Math.max(0,s.length-e.n)); break;
      [[case "reset": s=""; break; =>> ]]
      default: { const unreachable:never=e; return unreachable; }
    }
  }
  return encode(s);
}''', 'eq(f([{op:"append",s:"xy"},{op:"reset"}]),ø); eq(f([{op:"append",s:"Ab3x"},{op:"erase",n:1},{op:"erase",n:0}]),§)')
    add("tokenStream", "Yield encoded literals, expand runs, and stop at the terminator. Preserve exhaustiveness.",
        '''type Unit=["lit",string]|["run",string,number]|["end"];
export function* @(xs:Unit[]):Generator<string> {
  for(const x of xs){
    switch(x[0]){
      case "lit": yield encode(x[1]); break;
      [[case "run": for(let i=0;i<x[2];i++) yield encode(x[1]); break; =>> ]]
      case "end": return;
      default: { const neverUnit:never=x; throw neverUnit; }
    }
  }
}''', 'eq([...f([["run","",2],["lit","Ab3"],["end"],["lit","xy"]])],[ø,ø,§]); eq([...f([["run","xy",0]])],[])')
    add("selectStencil", "Compile a stencil into a lazy encoder. Keep exhaustive variant checking.",
        '''type Stencil={kind:"fixed";s:string}|{kind:"prefix";p:string}|{kind:"input"};
export function @(t:Stencil):(s:string)=>string {
  switch(t.kind){
    case "fixed": return ()=>encode(t.s);
    case "input": return encode;
    [[case "prefix": return s=>encode(t.p+s); =>> ]]
    default: { const absent:never=t; return absent; }
  }
}''', 'eq(f({kind:"fixed",s:""})("xy"),ø); eq(f({kind:"input"})("xy"),µ); eq(f({kind:"prefix",p:"A"})("b3"),§)')
    add("visitCell", "Dispatch each cell to exactly one visitor method then encode. Retain the never check.",
        '''type Cell={tag:0}|{tag:1;b:boolean}|{tag:2;s:string};
interface Visitor {blank():string; flag(b:boolean):string; text(s:string):string}
export function @(c:Cell,v:Visitor):string {
  switch(c.tag){
    case 0:return encode(v.blank());
    [[case 1:return encode(v.flag(c.b)); =>> ]]
    case 2:return encode(v.text(c.s));
    default: { const rest:never=c; return rest; }
  }
}''', 'let n=0; const v={blank:()=>"",flag:(b:boolean)=>{ n++; return b?"":"Ab3" },text:(s:string)=>s}; eq(f({tag:0},v),ø); eq(f({tag:2,s:"xy"},v),µ); eq(n,0); eq(f({tag:1,b:false},v),§); eq(n,1)')
    add("flattenPages", "Walk page links iteratively, skip gaps and stop at the sentinel. Keep the exhaustive check.",
        '''type Page={type:"leaf";s:string;next:Page}|{type:"gap";next:Page}|{type:"stop"};
export function @(p:Page):string[] {
  const out:string[]=[];
  for(;;){
    switch(p.type){
      case "stop":return out;
      case "leaf":out.push(encode(p.s)); p=p.next; break;
      [[case "gap":p=p.next; break; =>> ]]
      default: { const missing:never=p; return missing; }
    }
  }
}''', 'eq(f({type:"stop"}),[]); eq(f({type:"leaf",s:"",next:{type:"gap",next:{type:"leaf",s:"Ab3",next:{type:"stop"}}}}),[ø,§])')

    category = "advanced_types"
    add("optionalPatch", "Emit an exact optional patch. Omit absent fields and retain explicit clears.",
        '''type Patch={ [K in "title"|"hint"]?:string|null };
export function @(s:string|null|undefined):Patch {
  return [[s===undefined ? {} : {title:s===null?null:encode(s)} =>> {title:s==null?s:encode(s)}]];
}''', 'const a:{title?:string|null}=f(undefined); eq(a,{}); eq(f(null),{title:null}); eq(f(""),{title:ø}); eq(f("Ab3"),{title:§})')
    add("mutablePair", "Produce an independently writable encoded pair from a readonly tuple.",
        '''type Writable<T>={[[ -readonly =>> readonly]] [K in keyof T]:T[K]};
type Pair=readonly [string,string];
export function @(p:Pair):Writable<Pair> { return [encode(p[0]),encode(p[1])]; }''',
        'const p=Object.freeze(["","Ab3"] as const); const q=f(p); eq(q,[ø,§]); q[0]="xy"; eq(p,["","Ab3"])')
    add("renameColumns", "Remap each column to a prefixed encoded field and require both outputs.",
        '''type Columns={a:string;b:string};
type Encoded={readonly [K in keyof Columns as `out_${K}`]:string};
export function @(c:Readonly<Columns>):Encoded {
  return {out_a:encode(c.a),[[out_b =>> b]]:encode(c.b)};
}''', 'const c=Object.freeze({a:"",b:"Ab3"}); const r:{out_a:string;out_b:string}=f(c); eq(r,{out_a:ø,out_b:§}); eq(c.a,"")')
    add("clearOverride", "Copy readonly options and delete the override on null. Preserve unrelated flags.",
        '''type Options={readonly flag:boolean;readonly title?:string};
type Draft={-readonly [K in keyof Options]:Options[K]};
export function @(src:Options,s:string|null):Draft {
  const next:Draft={...src};
  if(s===null) [[delete next.title =>> next.title=undefined]];
  else next.title=encode(s);
  return next;
}''', 'const a=Object.freeze({flag:false,title:"xy"}); eq(f(a,null),{flag:false}); eq(a.title,"xy"); eq(f(a,""),{flag:false,title:ø}); eq(f(a,"Ab3").title,§)')
    return rows


def build_multifile_candidates():
    rows = []

    def add(family, goal, module, exports, implementation, entry, tests):
        source = f'import {{ {exports} }} from "./{module}.js";\n' + entry
        rows.extend(variants(family, "crossfile", goal, source, tests,
                             module=(module, implementation)))
    add("streamSink", "Pipe encoded chunks into a sink until it declines more input.",
        "sink", "deliver, type Sink",
        '''export type Sink=(s:string)=>[[boolean =>> void]];
export function deliver(s:string,sink:Sink){ return sink(encode(s)); }''',
        '''export function @(xs:string[],sink:Sink):number {
  let n=0;
  for(const x of xs){ n++; if([[!deliver(x,sink) =>> deliver(x,sink)]]) break; }
  return n;
}''', 'const seen:string[]=[]; eq(f(["Ab3","","xy"],s=>seen.push(s)<2),2); eq(seen,[§,ø]); eq(f([],()=>true),0)')
    add("undoLog", "Store raw checkpoints and return the encoded previous checkpoint on undo.",
        "history", "History",
        '''export class History {
  private stack:[[string[] =>> number[]]]=[];
  save(s:string){ this.stack.push(s); }
  undo(){ const s=this.stack.pop(); return s===undefined?null:encode(s); }
}''',
        '''export function @(){
  const h=new History();
  return {save:(s:string)=>h.save([[s =>> s.length]]),undo:()=>h.undo()};
}''', 'const h=f(); h.save("Ab3"); h.save(""); eq(f().undo(),null); eq(h.undo(),ø); eq(h.undo(),§); eq(h.undo(),null)')
    add("scopedFormat", "Bind an encoder to a prefix without sharing state between scopes.",
        "scope", "Scope",
        '''export class Scope {
  constructor(private prefix:string){}
  render(s:string){ return encode([[this.prefix+s =>> s+this.prefix]]); }
}''',
        '''export function @(prefix:string):(s:string)=>string {
  const env=new Scope(prefix);
  return [[env.render.bind(env) =>> env.render]];
}''', 'const g=f("A"); const h=f(""); eq(g("b3"),§); eq(h(""),ø); eq(h("xy"),µ)')
    add("flushBuffer", "Buffer raw fragments until a null delimiter. Encode once per complete frame.",
        "buffer", "BufferState",
        '''export class BufferState {
  private data="";
  feed(s:[[string|null =>> string]]):string|undefined {
    if(s!==null){ this.data+=s; return undefined; }
    const out=encode(this.data); this.data=""; return out;
  }
}''',
        '''export function @(xs:(string|null)[]):string[] {
  const buf=new BufferState();
  const out:string[]=[];
  for(const s of xs){ const v=buf.feed([[s =>> s ?? ""]]); if(v!==undefined) out.push(v); }
  return out;
}''', 'eq(f(["A","b3",null,null,"xy"]),[§,ø]); eq(f([""]),[])')
    add("cancelFeed", "Expose an unsubscribe handle for a live encoded feed.",
        "feed", "Feed",
        '''export class Feed {
  private listeners=new Set<(s:string)=>void>();
  on(fn:(s:string)=>void):[[()=>void =>> void]]{
    this.listeners.add(fn);
    return ()=>{this.listeners.delete(fn);};
  }
  send(s:string){ for(const fn of this.listeners) fn(encode(s)); }
}''',
        '''export function @(fn:(s:string)=>void){
  const feed=new Feed();
  const stop=feed.on(fn);
  return {push:(s:string)=>feed.send(s),stop:[[stop =>> ()=>stop]]};
}''', 'const seen:string[]=[]; const h=f(s=>seen.push(s)); h.push(""); h.push("Ab3"); h.stop(); h.stop(); h.push("xy"); eq(seen,[ø,§])')
    add("replayCursor", "Expose a restartable iterable backed by a fresh encoded generator per traversal.",
        "cursor", "walk",
        '''export function* walk(xs:readonly string[]):Generator<[[string =>> number]]>{
  for(const x of xs) yield encode(x);
}''',
        '''export function @(xs:readonly string[]):Iterable<string>{
  [[return {[Symbol.iterator]:()=>walk(xs)}; =>> return walk(xs);]]
}''', 'const it=f(["","Ab3"]); eq([...it],[ø,§]); eq([...it],[ø,§]); eq([...f([])],[])')
    add("adapterFactory", "Construct the selected writer using the supplied separator. Encode after joining.",
        "writer", "Delimited, type WriterCtor",
        '''export type WriterCtor=new(sep:[[string =>> number]])=>{write(xs:string[]):string};
export class Delimited {
  constructor(private sep:string){}
  write(xs:string[]){ return encode(xs.join(this.sep)); }
}''',
        '''export function @(sep:string,xs:string[],C:WriterCtor=Delimited):string {
  return new C([[sep =>> sep.length]]).write(xs);
}''', 'eq(f("b",["A","3"]),§); eq(f(",",[]),ø); eq(f("",["x","y"]),µ)')
    add("middlewareChain", "Wrap an encoding terminal with middleware in declaration order. Allow short-circuiting.",
        "layers", "encode, type Layer",
        '''export type Layer=(s:string,next:(v:string)=>[[string =>> void]])=>string;''',
        '''export function @(layers:Layer[],s:string):string {
  const run=layers.[[reduceRight =>> reduce]]<(x:string)=>string>((next,layer)=>x=>layer(x,next),encode);
  return run(s);
}''', 'eq(f([(s,k)=>k(s+"b"),(s,k)=>k(s+"3")],"A"),§); eq(f([],""),ø); let n=0; eq(f([()=>"halt",(_,k)=>{n++; return k("")}],"xy"),"halt"); eq(n,0)')
    add("lazyResource", "Open a disposable resource only when used and always release after reading, including throws.",
        "resource", "consume, type Resource",
        '''export interface Resource {read():string; close():[[void =>> string]]}
export function consume(r:Resource){ return encode(r.read()); }''',
        '''export function @(open:()=>Resource,enabled:boolean):string|null {
  if(!enabled) return null;
  const r=open();
  [[try { return consume(r); } finally { r.close(); } =>> return consume(r);]]
}''', '''let n=0; const open=()=>({read:()=>"Ab3",close:()=>{n++}});
eq(f(()=>{throw 0},false),null); eq(f(open,true),§); eq(n,1);
let caught=false; try { f(()=>({read:()=>{throw 0},close:()=>{n++}}),true) } catch(e){ caught=e===0 }; eq(caught,true); eq(n,2)''')
    add("deferredBatch", "Schedule exactly one deferred flush for all pending raw fragments.",
        "schedule", "type Schedule, encode",
        '''export type Schedule=(work:[[()=>void =>> string]])=>void;''',
        '''export function @(schedule:Schedule,emit:(s:string)=>void){
  let pending:string|null=null;
  return (s:string)=>{
    const idle=[[pending===null =>> !pending]];
    pending=(pending??"")+s;
    if(idle) schedule(()=>{ const data=pending; pending=null; if(data!==null) emit(encode(data)); });
  };
}''', 'const q:(()=>void)[]=[]; const out:string[]=[]; const push=f(w=>q.push(w),s=>out.push(s)); push(""); push("A"); push("b3"); eq(q.length,1); eq(out,[]); q.shift()?.(); eq(out,[§]); push(""); q.shift()?.(); eq(out,[§,ø])')
    add("deltaView", "Publish encoded values only when raw input changes, including the first empty input.",
        "observable", "observe",
        '''export function observe(send:(v:[[string =>> number]])=>void){
  let last:string|undefined;
  return (s:string)=>{ if(s!==last){ last=s; send(encode(s)); } };
}''',
        '''export function @(xs:string[]):string[] {
  const out:string[]=[];
  const push=observe(v=>out.push([[v =>> String(v)]]));
  xs.forEach(push);
  return out;
}''', 'eq(f(["","","Ab3","Ab3",""]),[ø,§,ø]); eq(f([]),[])')
    add("symbolSlot", "Use the shared unique symbol for a non-string keyed encoding method.",
        "protocol", "renderSlot, type Printable",
        '''export const renderSlot=Symbol("render");
export interface Printable { [renderSlot]():[[string =>> number]] }
export function packet(s:string):Printable { return {[renderSlot]:()=>encode(s)}; }''',
        '''export { packet } from "./protocol.js";
export function @(p:Printable):string { return [[p[renderSlot]() =>> p[renderSlot] ]]; }''',
        'const {packet}=await import("./entry.js"); eq(f(packet("")),ø); eq(f(packet("Ab3")),§); eq(Object.keys(packet("xy")),[])')
    add("priorityDrain", "Drain buckets in ascending numeric priority, preserving FIFO within each bucket.",
        "bucket", "Bucket",
        '''export class Bucket {
  private items:string[]=[];
  add(s:string){ this.items.push(s); }
  drain():[[string[] =>> string]] { return this.items.map(encode); }
}''',
        '''export function @(jobs:[number,string][]):string[] {
  const bins=new Map<number,Bucket>();
  for(const [p,s] of jobs){
    const b=bins.get(p)??new Bucket(); b.add(s); bins.set(p,b);
  }
  return [...bins].sort(([a],[b])=>[[a-b =>> b-a]]).flatMap(([,b])=>b.drain());
}''', 'eq(f([[10,"xy"],[0,""],[0,"Ab3"]]),[ø,§,µ]); eq(f([]),[])')
    add("checkpoints", "Commit staged fragments as one encoded string or discard them on rollback.",
        "stage", "Stage",
        '''export class Stage {
  private raw="";
  append(s:string){this.raw+=s;}
  finish(commit:[[boolean =>> string]]){
    const raw=this.raw; this.raw="";
    return commit?encode(raw):null;
  }
}''',
        '''export function @(steps:(string|boolean)[]):(string|null)[] {
  const stage=new Stage();
  const log:(string|null)[]=[];
  for(const x of steps){
    if(typeof x==="string") stage.append(x);
    else log.push(stage.finish([[x =>> String(x)]]));
  }
  return log;
}''', 'eq(f(["xy",false,true,"A","b3",true,"x"]),[null,ø,§]); eq(f([]),[])')
    add("promiseBridge", "Bridge a callback into a promise. A null error denotes success, including empty text.",
        "legacy", "type Start, encode",
        '''export type Start=(done:(error:[[string|null =>> string]],s:string)=>void)=>void;''',
        '''export function @(start:Start):Promise<string> {
  return new Promise((resolve,reject)=>{
    start((error,s)=>{ if([[error!==null =>> error]]) reject(error); else resolve(encode(s)); });
  });
}''', 'eq(await f(done=>done(null,"")),ø); eq(await f(done=>done(null,"Ab3")),§); eq(await f(done=>done("","xy")).then(()=>false,(e:unknown)=>e===""),true)')
    return rows


def skeleton(code):
    """Lexical fingerprint ignoring comments, names, literals and layout."""
    keywords = set("export import from class interface function const let var type if else "
                   "return for while of in new switch case default break try catch finally "
                   "throw async await extends readonly typeof instanceof yield null undefined true false toUpperCase toLowerCase padStart repeat slice join".split())
    tokens = re.findall(r'''//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|'''
                        r'''\x60[^\x60]*\x60|[\w$]+|[^\s]''', code, re.S)
    return " ".join(t if t in keywords else "_" if re.match(r"[\w$]", t)
                    else "L" if t[0] in "'\"\x60" else t for t in tokens
                    if not t.startswith(("//", "/*")) and t != ";")


def sources(row, reference):
    if "broken_files" in row:
        return list((row.get("reference_files" if reference else "broken_files") or {}).values())
    val = row.get("reference_solution" if reference else "broken_code") or ""
    return [val] if val else []


def exports(code):
    names = set(re.findall(r"\bexport\s+(?:default\s+)?(?:async\s+)?"
                           r"(?:class|function|const|let|type|interface|enum)\s*\*?\s*(\w+)", code))
    for group in re.findall(r"export\s+(?:type\s+)?\{([^}]*)\}", code):
        names.update(part.split()[-1] for part in group.split(",") if part.strip())
    return names


def audit(single, multi, *, extra_suites=()):
    locked_api, locked_code, locked_tests = set(), set(), set()
    for filename in ("eval_ts_v1.jsonl", "eval_ts_multifile_v1.jsonl", *extra_suites):
        for line in (DATA / filename).read_text().splitlines():
            row = json.loads(line)
            locked_tests.add(skeleton(row["test_code"]))
            for reference in (False, True):
                for code in sources(row, reference):
                    locked_api.update(exports(code))
                    locked_code.add(skeleton(code))

    seen = set()
    families = {}
    for row in single + multi:
        task = row["task_id"]
        for reference in (False, True):
            files = sources(row, reference)
            bodies = []
            for code in files:
                overlap = exports(code) & locked_api
                # Check the underlying family without the policy helper as well.
                body = re.sub(r"^(?:export )?function encode\(s: string\).*\n", "", code)
                bodies.append(skeleton(body))
                if overlap or skeleton(code) in locked_code or skeleton(body) in locked_code:
                    raise ValueError(f"{task} overlaps evaluation code or exports {overlap}")
                if "=>>" in code or not code.strip():
                    raise ValueError(f"{task} malformed mutation")
            if reference:
                family = families.setdefault(tuple(sorted(bodies)), row["family_id"])
                if family != row["family_id"]:
                    raise ValueError(f"{task} duplicates family {family}")
            key = reference, tuple(sorted(map(skeleton, files)))
            if key in seen:
                raise ValueError(f"{task} duplicate normalized project")
            seen.add(key)
        if skeleton(row["test_code"]) in locked_tests:
            raise ValueError(f"{task} overlaps evaluation tests")
    if len({r["task_id"] for r in single+multi}) != len(single)+len(multi):
        raise ValueError("Duplicate IDs")
    for label, rows in (("single", single), ("multifile", multi)):
        counts = Counter(r["family_id"] for r in rows)
        print(f"{label}: {len(rows)} rows, {len(counts)} families, sizes {dict(Counter(counts.values()))}")
        if max(counts.values()) > 25:
            raise ValueError("Oversized family")
    print("Single quotas", dict(Counter(r["category"] for r in single)))
    print("Evaluation export, code skeleton and test skeleton overlaps: 0", flush=True)


def verify(row):
    from verifier.ts_sandbox import TsTask, capture_ts_compiler_error, verify_ts_candidate
    from verifier.ts_multifile_sandbox import (
        TsMultiFileTask, capture_ts_multifile_error, verify_ts_multifile_candidate,
    )

    multi = "broken_files" in row
    if multi:
        task = TsMultiFileTask.from_dict(row)
        compiled, diagnostic = capture_ts_multifile_error(task.broken_files, task.test_code)
    else:
        task = TsTask.from_dict(row)
        compiled, diagnostic = capture_ts_compiler_error(
            task.broken_code, test_code=task.test_code, extra_files=task.extra_files,
            tsconfig_overrides=task.tsconfig_overrides)

    def run(reference):
        if multi:
            return verify_ts_multifile_candidate(
                task, "", is_raw_files=True, run_strict_lint=reference,
                raw_files=task.reference_files if reference else task.broken_files)
        return verify_ts_candidate(
            task, task.reference_solution if reference else task.broken_code,
            is_raw_code=True, run_strict_lint=reference)

    if compiled:
        bad = run(False)
        diagnostic = bad.test_output
        if (bad.anti_cheat_triggered or not bad.compile_pass or bad.tests_pass
                or not diagnostic or diagnostic.startswith(("TIMEOUT", "ERROR:"))):
            raise ValueError(f"{task.task_id}: expected a behavioral failure: {bad}")
        error = "RUNTIME_TEST"
    else:
        match = re.search(r"error (TS\d+)", diagnostic)
        if not match:
            raise ValueError(f"{task.task_id}: missing compiler diagnostic: {diagnostic}")
        error = match[1]
    good = run(True)
    if good.anti_cheat_triggered or not (good.compile_pass and good.tests_pass and good.strict_clean):
        raise ValueError(f"{task.task_id}: reference failed: {good}")
    return dict(row, broken_compile_pass=compiled, compiler_error=diagnostic[:2400], error_code=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-verify", action="store_true", help="Audit only, without writing JSONL")
    parser.add_argument("--limit-families", type=int, help="First N families per output")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit_families is not None and args.limit_families < 1):
        parser.error("Workers and family limits must be positive")

    single, multi = build_single_candidates(), build_multifile_candidates()
    if (Counter(r["category"] for r in single) != QUOTAS or len(multi) < 300
            or len({r["family_id"] for r in single}) < 50
            or len({r["family_id"] for r in multi}) < 15):
        raise ValueError("Curriculum size mismatch")
    if args.limit_families:
        for rows in (single, multi):
            keep = list(dict.fromkeys(r["family_id"] for r in rows))[:args.limit_families]
            rows[:] = [r for r in rows if r["family_id"] in keep]
    audit(single, multi)
    if args.skip_verify:
        return
    verified = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(verify, single+multi), 1):
            verified.append(row)
            if i % 25 == 0:
                print(f"Verified {i}/{len(single)+len(multi)}", flush=True)
    for label, rows in (("single", verified[:len(single)]), ("multifile", verified[len(single):])):
        path = DATA / f"train_ts_v2_{label}.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        print(f"Wrote {len(rows)} to {path}")


if __name__ == "__main__":
    main()
