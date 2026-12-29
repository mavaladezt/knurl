"""Generate targeted TS v3 repairs. --skip-verify writes unverified previews."""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))

from data import generate_train_ts_v1 as old
from data import generate_train_ts_v2 as base
from training import build_ts_v1_dataset as v1
from training import build_ts_v2_dataset as builder


def variants(*args, **kwargs):
    # Share the tested policy oracles and mutation syntax, but give greenfield
    # prompts the full encoding rule too.
    for row in base.variants(*args, **kwargs):
        policy = row["task_id"].split("_")[-1]
        row["description"] += f" For a string s, encode(s) returns {base.POLICIES[policy][0]}."
        row["task_id"] = row["task_id"].replace("ts_v2_", "ts_v3_extra_")
        row["source"] = row["source"].replace("_v2", "_v3_extra")
        row["verified"] = False
        yield row


def build_single_candidates():
    rows = []

    def add(name, goal, code, checks):
        rows.extend(variants(name, category, goal, code, checks))

    category = "nullability"
    add("nestedFallback", "Encode the first present value from primary then backup, or return null.",
        '''type Panel = { primary?: { value?: string|null }|null; backup?: string };
export function @(p: Panel|null): string|null {
  const text = [[p?.primary?.value ?? p?.backup =>> p.primary.value || p.backup]];
  return text == null ? null : encode(text);
}''', 'eq(f(null),null); eq(f({primary:null,backup:"xy"}),µ); eq(f({primary:{value:""},backup:"xy"}),ø); eq(f({primary:{value:"Ab3"}}),§)')
    add("callbackFence", "Apply the original optional transform to every item before encoding. Without it return an empty list.",
        '''export function @(cfg: { transform?: (x:string)=>string }, xs: string[]): string[] {
  [[const apply = cfg.transform;
  if (!apply) return [];
  return xs.map(x => encode(apply(x))); =>> if (!cfg.transform) return [];
  return xs.map(x => encode(cfg.transform(x)));]]
}''', '''const c: {transform?:(x:string)=>string} = {transform:x=>{ delete c.transform; return x.trim() }};
eq(f(c,[" Ab3","xy "]),[§,µ]); eq(f(c,["xy"]),[])''')
    add("bucketProbe", "Encode an indexed Map bucket item. Distinguish missing bucket, missing item and hit.",
        '''export function @(m: ReadonlyMap<number,readonly string[]>, k:number, i:number) {
  const bucket = m.get(k);
  [[if (!bucket) return {status:"absent"}; =>> if (!m.has(k)) return {status:"absent"};]]
  const value = bucket[i];
  [[if (value === undefined) return {status:"gap"}; =>> if (!bucket.length) return {status:"gap"};]]
  return {status:"hit", text:encode(value)};
}''', '''const m=new Map([[2,["Ab3",""]]]);
eq(f(m,1,0),{status:"absent"}); eq(f(m,2,3),{status:"gap"}); eq(f(m,2,1),{status:"hit",text:ø}); eq(f(m,2,0),{status:"hit",text:§})''')
    add("neighborWindow", "Encode the concatenation at i and i+1, returning undefined if either slot is absent.",
        '''export function @(xs: readonly (string|null)[], i:number): string|undefined {
  const a=xs[i], b=xs[i+1];
  [[if (a == null || b == null) return undefined; =>> if (a === null || b === null) return undefined;]]
  return encode(a.concat(b));
}''', 'eq(f(["A","b3"],0),§); eq(f(["","xy"],0),µ); eq(f(["x"],0),undefined); eq(f([null,"y"],0),undefined)')

    category = "async_errors"
    add("rejectEnvelope", "Return an encoded success or preserve the exact rejection as an unknown cause, including synchronous throws.",
        '''type Receipt = {ok:true; text:string} | {ok:false; cause:unknown};
export async function @(read:()=>Promise<string>): Promise<Receipt> {
  try {
    return {ok:true, text:encode([[await read() =>> read()]])};
  } catch (cause) {
    return {ok:false, cause:[[cause =>> cause.message]]};
  }
}''', '''eq(await f(async()=>"Ab3"),{ok:true,text:§});
const cause={id:9}; const r=await f(()=>Promise.reject(cause));
eq(r.ok,false); if (!r.ok) eq(r.cause===cause,true); eq(await f(()=>{ throw null }),{ok:false,cause:null})''')
    add("retrySignal", "Retry once only for an Error named Busy. Propagate all other failures unchanged.",
        '''export async function @(run:()=>Promise<string>): Promise<string> {
  try {
    return encode(await run());
  } catch (e) {
    if ([[e instanceof Error && e.name === "Busy" =>> e.name === "Busy"]]) return encode(await run());
    throw e;
  }
}''', '''let n=0; const busy=Object.assign(new Error(),{name:"Busy"});
eq(await f(async()=>{ if (++n===1) throw busy; return "xy" }),µ);
n=0; const fake={name:"Busy"}; eq(await f(async()=>{ n++; throw fake }).catch(e=>e===fake),true); eq(n,1);
n=0; eq(await f(async()=>{ n++; throw busy }).catch(e=>e===busy),true); eq(n,2)''')
    add("promiseFork", "Map fulfillment to encoded text and rejection to a typed recovery value using the supplied classifier.",
        '''type Fork<T> = {tag:"saved"; text:string} | {tag:"recovered"; detail:T};
export function @<T>(job:Promise<string>, classify:(cause:unknown)=>T): Promise<Fork<T>> {
  return job.then<[[Fork<T>, Fork<T> =>> Fork<T>]]>(
    s => ({tag:"saved", text:encode(s)}),
    (reason:unknown) => ({tag:"recovered", detail:[[classify(reason) =>> reason]]})
  );
}''', '''eq(await f(Promise.resolve("Ab3"),String),{tag:"saved",text:§});
const r=await f(Promise.reject(0),x=>x===0); if (r.tag==="recovered") { const b:boolean=r.detail; eq(b,true) } else throw Error()''')
    add("finallyTicket", "Encode the awaited job and release exactly once after settlement. Preserve rejection when release succeeds.",
        '''export async function @(job:Promise<string>, release:()=>Promise<void>):Promise<string> {
  try {
    return [[encode(await job) =>> job.then(encode)]];
  } finally {
    [[await release(); =>> return release();]]
  }
}''', '''const log:string[]=[]; const close=async()=>{ await Promise.resolve(); log.push("close") };
eq(await f(Promise.resolve().then(()=>{ log.push("done"); return "" }),close),ø); eq(log,["done","close"]);
eq(await f(Promise.reject("bad"),close).catch(e=>e),"bad"); eq(log,["done","close","close"])''')

    category = "discriminated_unions"
    add("redirectTrail", "Follow redirects to a literal or a tombstone. Encode the literal, otherwise return null.",
        '''type Trail<T> = {op:"next"; to:Trail<T>} | {op:"end"; data:T} | {op:"gone"};
export function @<T>(node:Trail<T>, show:(x:T)=>string): string|null {
  while (node.op === "next") node = node.to;
  return [[node.op === "gone" ? null : encode(show(node.data)) =>> encode(show(node.data))]];
}''', 'eq(f<number>({op:"next",to:{op:"end",data:3}},n=>"Ab"+n),§); eq(f({op:"gone"},String),null); eq(f({op:"end",data:""},String),ø)')
    category = "advanced_types"
    add("payloadWitness", "Extract the value type of successful events only. Encode successes with the supplied renderer, skip failures.",
        '''type EventRow = {ok:true; value:string} | {ok:true; value:number} | {ok:false; value:Error};
export type SuccessData<T> = T extends {[[ok:true; value:infer V =>> value:infer V]]} ? V : never;
export function @(xs:EventRow[], show:(v:SuccessData<EventRow>)=>string):string[] {
  return xs.flatMap(x=>[[x.ok ? [encode(show(x.value))] : [] =>> [encode(show(x.value))]]]);
}''', '''
const render=(x:string|number)=>typeof x==="string"?x:"Ab"+x;
eq(f([{ok:true,value:3},{ok:false,value:new Error()},{ok:true,value:"xy"}],render),[§,µ])''')
    add("requiredReaders", "Require a reader for every key including optional keys. Encode its output for the requested key.",
        '''export type FieldReaders<T> = { [K in keyof T][[-? =>> ?]]: (v:T[K])=>string };
export function @<T,K extends keyof T>(obj:T, k:K, readers:FieldReaders<T>):string {
  return encode(readers[k](obj[k]));
}''', '''const obj:{n:number;s?:string}={n:3}; const readers={n:(x:number)=>"Ab"+x,s:(x:string|undefined)=>x??"xy"};
eq(f(obj,"n",readers),§); eq(f(obj,"s",readers),µ)''')
    category = "guards_overloads"
    add("taggedSample", "Keep only non-null objects with kind sample and a string raw field. Encode in order.",
        '''function isSample(x:unknown): [[x is {kind:"sample";raw:string} =>> boolean]] {
  return typeof x==="object" && x!==null && "kind" in x && x.kind==="sample"
    && "raw" in x && typeof x.raw==="string";
}
export function @(xs:unknown[]):string[] {
  return xs.filter(isSample).map(x=>encode(x.raw));
}''', 'eq(f([null,3,{kind:"sample",raw:"Ab3"},{kind:"sample",raw:0},{raw:"xy"},{kind:"sample",raw:""}]),[§,ø])')
    category = "generics"
    add("partitionProof", "Use the predicate to narrow accepted items before rendering and encoding. Preserve other items in order.",
        '''export function @<T,U extends T>(xs:readonly T[], accept:(v:T)=>[[v is U =>> boolean]], show:(v:U)=>string): [string[],T[]] {
  const hits:string[]=[], rest:T[]=[];
  for (const x of xs) {
    if (accept(x)) hits.push(encode(show(x)));
    else rest.push(x);
  }
  return [hits,rest];
}''', '''const xs=[3,null,1,"xy"]; eq(f(xs,(x):x is number=>typeof x==="number",n=>n===3?"Ab"+n:""),[[§,ø],[null,"xy"]])''')
    return rows


def build_multifile_candidates():
    rows = []

    def add(name, category, goal, core, entry, checks, barrel=None):
        for row in variants(name, category, goal, entry, checks, module=("core", core)):
            if barrel:
                for key, content in zip(("broken_files", "reference_files"), barrel):
                    row[key]["src/index.ts"] = content + '\n'
            rows.append(row)

    add("sealedRoute", "branded_readonly", "Append a newly sealed encoded route without mutating the input. Retain the brand.",
        '''declare const routeMark: unique symbol;
export type RouteSeal = string & {readonly [routeMark]:true};
export function sealRoute(s:string):[[RouteSeal =>> string]] { return encode(s) as RouteSeal; }''',
        '''import {sealRoute, type RouteSeal} from "./core.js";
export function @(prior:readonly RouteSeal[], raw:string): readonly RouteSeal[] {
  [[return [...prior,sealRoute(raw)]; =>> prior.push(sealRoute(raw)); return prior;]]
}''', '''const a=f([],"Ab3"); const b:readonly import("./core.js").RouteSeal[]=f(Object.freeze(a),"");
eq(a,[§]); eq(b,[§,ø])''')
    add("vaultRevision", "branded_readonly", "Replace a frozen revision's label with encoded text, keeping its branded key.",
        '''export type RevisionKey = number & {readonly __revision:"rev"};
export type RevisionView = Readonly<{key:[[RevisionKey =>> number]]; label:string}>;
export function revisionSeed(key:number):RevisionView { return {key:key as RevisionKey,label:""}; }''',
        '''import {encode, type RevisionView, type RevisionKey} from "./core.js";
export function @(v:RevisionView, raw:string):Readonly<{key:RevisionKey;label:string}> {
  [[return {...v,label:encode(raw)}; =>> v.label=encode(raw); return v;]]
}''', '''const {revisionSeed}=await import("./core.js"); const a=Object.freeze(revisionSeed(5));
eq(f(a,"xy"),{key:5,label:µ}); eq(a.label,""); eq(f(a,"Ab3").label,§)''')
    add("dispatchBarrel", "interface_drift", "Re-export DispatchSlip and encode through index. Build a slip with numeric batch and encoded label.",
        '''export interface DispatchSlip { batch:[[number =>> string]]; label:string }''',
        '''import {encode, type DispatchSlip} from "./index.js";
export function @(batch:number,s:string):DispatchSlip {
  return {batch, [[label =>> title]]:encode(s)};
}''', '''const slip:import("./index.js").DispatchSlip=f(0,"xy"); const n:number=slip.batch;
eq(n,0); eq(slip.label,µ); eq(f(2,""),{batch:2,label:ø})''',
        ('export {encode, type DispatchSlip as OldSlip} from "./core.js";',
         'export {encode, type DispatchSlip} from "./core.js";'))
    add("fanoutStage", "generic_pipeline", "Expand each input into zero or more intermediate values, render and encode each in order.",
        '''export function expandStage<A,B>(xs:readonly A[], step:(a:A)=>readonly B[]):[[B[] =>> A[]]] {
  return xs.flatMap(step);
}''',
        '''import {encode,expandStage} from "./core.js";
export function @<A,B>(xs:readonly A[],step:(x:A)=>readonly B[],render:(b:[[B =>> A]])=>string):string[] {
  return expandStage(xs,step).map(b=>encode(render(b)));
}''', '''eq(f([true,false],x=>x?[3,0]:[],n=>n===0?"":"Ab"+n),[§,ø]); eq(f(["xy"],x=>[{x}],v=>v.x),[µ])''')
    add("layerLookup", "strict_null_crossfile", "Find the first layer containing the key. Null masks lower layers. Missing and masked entries yield null.",
        '''export function locateLayer(layers:ReadonlyMap<string,string|null>[], key:string):[[string|null|undefined =>> string]] {
  return layers.find(m=>m.has(key))?.get(key);
}''',
        '''import {locateLayer,encode} from "./core.js";
export function @(layers:ReadonlyMap<string,string|null>[], key:string):string|null {
  const value=locateLayer(layers,key);
  return [[value == null ? null : encode(value) =>> encode(value)]];
}''', '''const a=new Map([["k","Ab3"]]); eq(f([],"k"),null); eq(f([new Map(),a],"k"),§);
eq(f([new Map([["k",null]]),a],"k"),null); eq(f([new Map([["k",""]]),a],"k"),ø)''')
    add("remoteOutcome", "async_boundary", "Convert thrown errors and rejected promises into failed outcomes with original cause. Encode successes only.",
        '''export type RemoteOutcome<T> = {ok:true; value:T}|{ok:false; cause:unknown};
export async function settleRemote<T>(load:()=>Promise<T>):Promise<RemoteOutcome<T>> {
  try { return {ok:true,value:[[await load() =>> load()]]}; }
  catch (cause) { return {ok:false,cause}; }
}''',
        '''import {settleRemote,encode,type RemoteOutcome} from "./core.js";
export async function @(load:()=>Promise<string>):Promise<RemoteOutcome<string>> {
  const r=await settleRemote(load);
  [[if (!r.ok) return r; =>> if (!r.ok) console.warn(r.cause);]]
  return {ok:true,value:encode(r.value)};
}''', '''eq(await f(async()=>"Ab3"),{ok:true,value:§}); eq(await f(()=>Promise.reject(4)),{ok:false,cause:4});
eq(await f(()=>{ throw null }),{ok:false,cause:null})''')
    return rows


def project_shape(row, reference):
    # Ignore the policy helper so a different encoding cannot hide a reused task.
    return tuple(sorted(base.skeleton(re.sub(r"^(?:export )?function encode\(s: string\).*\n", "", code))
                        for code in base.sources(row, reference)))


def audit(single, multi):
    suites = [(DATA / f"eval_ts_{suffix}.jsonl", count)
              for suffix, count in (("v1", 105), ("multifile_v1", 30), ("exercism_v1", 20))]
    locked = builder.Audit(v1, suites)
    prior = old.build_single_candidates() + old.build_multifile_candidates()
    prior += base.build_single_candidates() + base.build_multifile_candidates()
    for path in DATA.glob("train_ts_*.jsonl"):
        if path.name not in OUTPUTS:
            prior.extend(builder.load(path))
    families = {r["family_id"] for r in prior}
    ids = {r["task_id"] for r in prior}
    projects = {project_shape(r, side) for r in prior for side in (False, True)}
    for row in single + multi:
        if (row["family_id"] in families or row["family_id"].startswith("exercism_ts_")
                or row["task_id"] in ids or any(project_shape(row, side) in projects for side in (False, True))):
            raise ValueError(f"Training overlap: {row['task_id']}")
        locked.check(row, builder.units(row))
    report = locked.finish()
    base.audit(single, multi, extra_suites=("eval_ts_exercism_v1.jsonl",))
    return report


OUTPUTS = ("train_ts_v3_extra_single.jsonl", "train_ts_v3_extra_multifile.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    single, multi = build_single_candidates(), build_multifile_candidates()
    print(audit(single, multi))
    rows = single + multi
    if args.skip_verify:
        print("Unverified previews only. Regenerate without --skip-verify before bundling.")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(base.verify, rows))
    for name, group in zip(OUTPUTS, (rows[:len(single)], rows[len(single):])):
        (DATA / name).write_text("".join(json.dumps(dict(r, verified=not args.skip_verify)) + "\n"
                                        for r in group), encoding="utf-8")
        print(f"Wrote {len(group)} rows to {name}")


if __name__ == "__main__":
    main()
