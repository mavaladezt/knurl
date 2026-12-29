"""Generate Astra Rust v1.1. Use --skip-verify only for a local preview.

Each fixture embeds one or more coordinated [[reference~fault]] edits.
$view projects a borrowed word, $score transforms a u32 sample. The case
tables supply independent input/output oracles for downstream callers.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from textwrap import indent
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from data.cargo_templates import (
    ERRORS_CARGO_TOML as ERR, ITERTOOLS_CARGO_TOML as ITER,
    SERDE_CARGO_TOML as JSON, STD_CARGO_TOML as STD, TOKIO_CARGO_TOML as TOK,
)

VIEWS = [
    ("trim()", " abc ", "abc"),
    ("trim_start()", " abc ", "abc "),
    ("trim_end()", " abc ", " abc"),
    ("trim_matches('-')", "--ab-", "ab"),
    ("trim_start_matches('0')", "0010", "10"),
    ("trim_end_matches('.')", ".ab...", ".ab"),
    ('strip_prefix("id:").unwrap_or(s)', "id:abc", "abc"),
    ('strip_suffix(".rs").unwrap_or(s)', "foo.rs", "foo"),
    ("split_once('=').map_or(s, |p| p.1)", "a=b=c", "b=c"),
    ("rsplit_once('/').map_or(s, |p| p.0)", "a/b/c", "a/b"),
    ("split(':').next().unwrap_or_default()", "ab:cd", "ab"),
    ("rsplit('@').next().unwrap_or_default()", "a@b@cd", "cd"),
    ("split_whitespace().nth(1).unwrap_or_default()", "aa bb cc", "bb"),
    ("get(1..).unwrap_or_default()", "abcd", "bcd"),
    ("get(..2).unwrap_or_default()", "abcd", "ab"),
    ("get(1..3).unwrap_or_default()", "abcd", "bc"),
    ("split_inclusive(';').next().unwrap_or_default()", "a;b", "a;"),
    ("split_ascii_whitespace().last().unwrap_or_default()", "a b c ", "c"),
    ("trim_matches(char::is_numeric)", "1ab2", "ab"),
    ("trim_start_matches(char::is_alphabetic)", "ab12", "12"),
]

# All scores map 6 to a distinct-from-input, nonzero value.
SCORES = [
    ("x.saturating_add(7)", 13), ("x.saturating_sub(4)", 2),
    ("x.wrapping_mul(3)", 18), ("x.wrapping_pow(2)", 36),
    ("x.rotate_left(2)", 24), ("x.rotate_right(1)", 3),
    ("x.count_ones()", 2), ("x.count_zeros()", 30),
    ("x.leading_zeros()", 29), ("x.trailing_zeros()", 1),
    ("x.swap_bytes()", 100663296), ("x.reverse_bits()", 1610612736),
    ("x.abs_diff(15)", 9), ("x.clamp(8, 20)", 8),
    ("x.div_ceil(4)", 2), ("x ^ 12", 10), ("x | 9", 15),
    ("x & 3", 2), ("x % 5", 1), ("x.wrapping_neg()", 4294967290),
]

# A second sample (22) distinguishes operations with coincident scores at 6.
SECOND = (29, 18, 66, 484, 88, 11, 3, 29, 27, 1, 369098752,
          1744830464, 7, 20, 6, 26, 31, 2, 2, 4294967274)

FAMILIES = {}


def family(name, goal, code, test, cargo=STD):
    if name in FAMILIES:
        raise ValueError(name)
    FAMILIES[name] = (cluster, goal, code, test, cargo)


cluster = "lifetime"
family("crosscut", "Keep each field usable after the opposite source is dropped.", """
pub struct Crosscut<'a, 'b>(pub &'a str, pub &'b str);
pub fn crosscut<'a, 'b>(s: &'a str, tag: &[['b~'a]] str) -> Crosscut<'a, 'b> {
    Crosscut($view, tag)
}""", """
let left = { let t = String::from("tag"); crosscut($in, &t).0 };
let right = { let s = String::from($in); crosscut(&s, "tag").1 };
assert_eq!((left, right), ($out, "tag"));""")

family("overlay", "Write a projection through a short slot borrow and return its previous occupant.", """
pub fn overlay<'a>(slot: &[[~'a]] mut &'a str, s: &'a str) -> &'a str {
    std::mem::replace(slot, $view)
}""", """
let mut slot = "old";
let old = overlay(&mut slot, $in);
assert_eq!((old, slot), ("old", $out));""")

family("catalogue", "Keep lookup keys independent from both the index and its source.", """
pub struct Catalogue<'a>(pub Vec<(&'a str, &'a str)>);
impl<'a> Catalogue<'a> {
    pub fn resolve(&self, key: &str) -> Option<&[['a~'_]] str> {
        self.0.iter().find(|p| p.0 == key).map(|&(_, s)| $view)
    }
}""", """
let v = Catalogue(vec![("k", $in)]).resolve("k");
assert_eq!(v, Some($out));
assert_eq!(Catalogue(vec![]).resolve("k"), None);""")

family("border", "Yield projected rows lazily with a borrowed filter and independent row lifetime.", """
pub fn border<'a: 'b, 'b>(rows: &'a [&'a str], needle: &'b str)
    -> impl Iterator<Item=&[['a~'b]] str> + 'b {
    rows.iter().copied().filter(move |v| v.contains(needle)).map(|s| $view)
}""", """
let rows = [$in];
let v = { let n = String::new(); let hit = border(&rows, &n).next(); hit };
assert_eq!(v, Some($out));""")

family("joint", "Allow the fallback to expire while the successful projection is retained.", """
pub fn joint<'a, 'b>(input: Option<&'a str>, fallback: &'b str)
    -> Result<&'a str, &[['b~'a]] str> {
    input.map(|s| $view).ok_or(fallback)
}""", """
let ok = joint(Some($in), &String::from("missing")).unwrap();
assert_eq!(ok, $out);
assert_eq!(joint(None, "missing"), Err("missing"));""")

family("probe", "Use one borrowed projection callback on independent input and scratch storage.", """
pub fn probe<'a, F>(s: &'a str, f: F) -> (&'a str, usize)
where F: [[for<'r> Fn(&'r str) -> &'r str~Fn(&'a str) -> &'a str]] {
    let tmp = s.to_uppercase();
    (f($view), f(&tmp).len())
}""", """
assert_eq!(probe($in, str::trim), ($out.trim(), $in.trim().len()));""")

family("lens", "Store a reusable string lens whose captures may be shorter lived than its input.", """
pub type Optic<'c> = dyn [[for<'a> Fn(&'a str) -> &'a str~Fn(&'c str) -> &'c str]] + 'c;
pub struct Lens<'c>(pub Box<Optic<'c>>);
impl Lens<'_> {
    pub fn focus<'b>(&self, s: &'b str) -> &'b str {
        (self.0)($view)
    }
}""", """
let result = {
    let enabled = true;
    let l = Lens(Box::new(|x| if enabled { x } else { "" }));
    l.focus($in)
};
assert_eq!(result, $out);""")

family("visitor", "Permit a stateful visitor to inspect transient projections without retaining them.", """
pub fn visit_words<F>(words: Vec<String>, mut f: F) -> Vec<usize>
where F: [[for<'r> FnMut(&'r str) -> &'r str~FnMut(&'static str) -> &'static str]] {
    words.into_iter().map(|word| {
        let s = word.as_str();
        f($view).len()
    }).collect()
}""", """
let mut n = 0;
let lengths = visit_words(vec![$in.into(), $in.into()], |v| { n += 1; v });
assert_eq!((lengths,n), (vec![$out.len();2],2));""")

family("receipt", "Decode a borrowed pair generically and project the second element without copying.", """
use serde::Deserialize;
pub fn receipt<'de, T: [[Deserialize<'de>~serde::de::DeserializeOwned]]>(raw: &'de str)
    -> serde_json::Result<(T, &'de str)> {
    let (key, s): (T, &str) = serde_json::from_str(raw)?;
    Ok((key, $view))
}""", """
let raw = serde_json::to_string(&("key", $in)).unwrap();
let p = receipt::<&str>(&raw).unwrap();
assert_eq!(p, ("key", $out));
assert!(raw.as_bytes().as_ptr_range().contains(&p.1.as_ptr()));""", JSON)

family("postcard", "Deserialize a borrowed newtype through a custom visitor-free implementation.", """
use serde::{Deserialize, Deserializer};
#[derive(Debug)]
pub struct Postcard<'a>(pub &'a str);
impl<'de[[ : 'a~]], 'a> Deserialize<'de> for Postcard<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = <&str>::deserialize(d)?;
        Ok(Self($view))
    }
}""", """
let raw = serde_json::to_string($in).unwrap();
let p: Postcard<'_> = serde_json::from_str(&raw).unwrap();
assert_eq!(p.0, $out);
assert!(serde_json::from_str::<Postcard>("42").is_err());""", JSON)

family("packet", "Deserialize a nested borrowed sequence and move a projected field out of its envelope.", """
#[derive(serde::Deserialize)]
pub struct Packet<'p> {
    [[#[serde(borrow)]~]]
    pub parts: Vec<&'p str>,
}
pub fn unpack(raw: &str) -> serde_json::Result<Option<&str>> {
    let p: Packet<'_> = serde_json::from_str(raw)?;
    Ok(p.parts.into_iter().last().map(|s| $view))
}""", r'''
let raw = serde_json::json!({"parts":["old", $in]}).to_string();
assert_eq!(unpack(&raw).unwrap(), Some($out));
assert_eq!(unpack(r#"{"parts":[]}"#).unwrap(), None);''', JSON)

family("window", "Expose a projected string while keeping its cell read-locked.", """
use std::cell::{Ref, RefCell};
pub struct Window(pub RefCell<(String, usize)>);
impl Window {
    pub fn visible(&self) -> Ref<'_, str> {
        [[Ref::map(self.0.borrow(), |pair| {~let pair = self.0.borrow(); {]]
            let s = pair.0.as_str();
            $view
        }[[)~]]
    }
}""", """
let w = Window(std::cell::RefCell::new(($in.into(), 3)));
let guard = w.visible();
assert_eq!(&*guard, $out);
assert!(w.0.try_borrow_mut().is_err());
drop(guard);
assert!(w.0.try_borrow_mut().is_ok());""")

family("shelf", "Map a fallible cell lookup into an optional read guard.", """
use std::cell::{Ref, RefCell};
pub fn shelf(cell: &RefCell<Vec<String>>, i: usize) -> Option<Ref<'_, str>> {
    Ref::[[filter_map~map]](cell.borrow(), |v| v.get(i).map(|word| {
        let s = word.as_str();
        $view
    })).ok()
}""", """
let c = std::cell::RefCell::new(vec![$in.into()]);
assert!(shelf(&c, 1).is_none());
let g = shelf(&c, 0).unwrap();
assert_eq!(&*g, $out);
assert!(c.try_borrow_mut().is_err());""")

family("forkguard", "Keep both independently droppable half-guards live over one tuple.", """
use std::cell::{Ref, RefCell};
pub fn fork_guard(cell: &RefCell<(String, u32)>) -> (Ref<'_, str>, Ref<'_, u32>) {
    Ref::[[map_split~map]](cell.borrow(), |p| {
        let s = p.0.as_str();
        ($view, &p.1)
    })
}""", """
let c = std::cell::RefCell::new(($in.into(), 4));
let (a,b) = fork_guard(&c);
assert_eq!((&*a,*b), ($out,4));
drop(a);
assert!(c.try_borrow_mut().is_err());""")

family("ribbon", "Yield disjoint mutable runs including a short tail, scoring each head once.", """
pub struct Ribbon<'a>(pub &'a mut [u32], pub usize);
impl<'a> Iterator for Ribbon<'a> {
    type Item = &'a mut [u32];
    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() || self.1 == 0 { return None; }
        let rest = [[std::mem::take(&mut self.0)~&mut *self.0]];
        let (run, tail) = rest.split_at_mut(self.1.min(rest.len()));
        self.0 = tail;
        let x = run[0];
        run[0] = $score;
        Some(run)
    }
}""", """
let mut a = [6,9,6];
let mut it = Ribbon(&mut a,2);
let p = it.next().unwrap();
let q = it.next().unwrap();
assert!(it.next().is_none());
assert_eq!((&*p, &*q), (&[$ans,9][..], &[$ans][..]));""")

family("backfill", "Advance a reverse mutable cursor while yielding both the slot and its computed score.", """
pub struct Backfill<'a>(pub &'a mut [u32]);
impl<'a> Iterator for Backfill<'a> {
    type Item = (&'a mut u32, u32);
    fn next(&mut self) -> Option<Self::Item> {
        let (v, rest) = [[std::mem::take(&mut self.0)~self.0]].split_last_mut()?;
        self.0 = rest;
        let x = *v;
        Some((v, $score))
    }
}""", """
let mut a = [1,6];
let mut it = Backfill(&mut a);
let (v,n) = it.next().unwrap();
let (w,_) = it.next().unwrap();
*w = n;
*v = 0;
assert_eq!(a, [$ans,0]);""")

family("tandem", "Partition a mutable stream into scored pairs and leave an odd sentinel alone.", """
pub struct Tandem<'a>(pub &'a mut [u32]);
impl<'a> Iterator for Tandem<'a> {
    type Item = (&'a mut u32, &'a mut u32);
    fn next(&mut self) -> Option<Self::Item> {
        if self.0.len() < 2 { return None; }
        let ([a,b], tail) = [[std::mem::take(&mut self.0)~self.0]].split_first_chunk_mut()?;
        self.0 = tail;
        let x = *a;
        *b = $score;
        Some((a,b))
    }
}""", """
let mut a = [6,0,6,0,9];
let mut it = Tandem(&mut a);
let p = it.next().unwrap();
let q = it.next().unwrap();
assert!(it.next().is_none());
assert_eq!((*p.1,*q.1), ($ans,$ans));
assert_eq!(a[4],9);""")

family("badge", "Borrow a projected label for plain badges and own decorated badges.", """
use std::borrow::Cow;
pub fn badge(s: &str, decorate: bool) -> Cow<'_, str> {
    let part = $view;
    if decorate {
        Cow::[[Owned(format!("[{part}]"))~Borrowed(&format!("[{part}]"))]]
    } else {
        Cow::Borrowed(part)
    }
}""", """
use std::borrow::Cow;
assert!(matches!(badge($in,false), Cow::Borrowed($out)));
assert_eq!(badge($in,true), format!("[{}]", $out));""")

family("archive", "Extract an owned projection from a consumed optional buffer.", """
pub fn archive(buf: Option<String>) -> Option<String> {
    buf.map(|v| {
        let s = v.as_str();
        ($view)[[.to_owned()~]]
    })
}""", """
assert_eq!(archive(Some($in.into())).as_deref(), Some($out));
assert_eq!(archive(None), None);""")

family("relay", "Compute a projection from either a static default or a caller-provided borrow.", """
pub fn relay<'a>(s: Option<&'a str>, default: &'static str) -> &[['a~'static]] str {
    let s = s.unwrap_or(default);
    $view
}""", """
let s = String::from($in);
assert_eq!(relay(Some(&s), ""), $out);
assert_eq!(relay(None, $in), $out);""")

family("zipview", "Pair a short mutable counter with a projection that can outlive it.", """
pub fn zip_view<'a, 'b>(s: &'a str, count: &'b mut usize)
    -> (&[['a~'b]] str, &'b mut usize) {
    let part = $view;
    *count += part.len();
    (part, count)
}""", """
let p = {
    let mut n = 1;
    let (part,c) = zip_view($in,&mut n);
    assert_eq!(*c, 1+$out.len());
    part
};
assert_eq!(p, $out);""")

cluster = "traits"
family("dial", "Keep the associated constructor available on concrete dials and support dynamic dispatch.", """
pub trait Dial {
    fn zero() -> Self [[where Self: Sized~]];
    fn turn(&self, value: u32) -> u32;
}
pub fn spin(d: &dyn Dial, x: u32) -> u32 {
    d.turn($score)
}""", """
struct D;
impl Dial for D {
    fn zero() -> Self { D }
    fn turn(&self, v:u32) -> u32 { v + 1 }
}
assert_eq!(spin(&D::zero(),6), $ans+1);""")

family("cascade", "Keep a consuming adapter on concrete stages while supporting borrowed dynamic stages.", """
pub trait Stage {
    fn apply(&self, x: u32) -> u32;
    fn chain(self, next: Self) -> [Self; 2] [[where Self: Sized~]] {
        [self, next]
    }
}
pub fn cascade(stages: &[&dyn Stage], x: u32) -> u32 {
    stages.iter().fold($score, |v, stage| stage.apply(v))
}""", """
struct Inc;
impl Stage for Inc { fn apply(&self,v:u32)->u32 {v+1} }
let [a,b] = Inc.chain(Inc);
assert_eq!(cascade(&[&a,&b],6), $ans+2);""")

family("erasure", "Bind the associated output of a dynamically dispatched sample source.", """
pub trait Feed {
    type Sample;
    fn poll(&mut self) -> Option<Self::Sample>;
}
pub fn sample(f: &mut dyn Feed[[<Sample=u32>~]]) -> Option<u32> {
    f.poll().map(|x| $score)
}""", """
struct Single(Option<u32>);
impl Feed for Single {
    type Sample = u32;
    fn poll(&mut self) -> Option<u32> { self.0.take() }
}
let mut f = Single(Some(6));
assert_eq!(sample(&mut f), Some($ans));
assert_eq!(sample(&mut f), None);""")

family("replica", "Clone a boxed mutable register through its erased duplication hook.", """
pub trait Register {
    fn clone_box(&self) -> Box<dyn Register>;
    fn put(&mut self, value: u32) -> u32;
}
pub struct Replica(pub Box<dyn Register>);
impl Clone for Replica {
    fn clone(&self) -> Self { Self(self.0.[[clone_box~clone]]()) }
}
impl Replica {
    pub fn store(&mut self, x: u32) -> u32 { self.0.put($score) }
}""", """
struct R(u32);
impl Register for R {
    fn clone_box(&self)->Box<dyn Register>{Box::new(R(self.0))}
    fn put(&mut self,v:u32)->u32{std::mem::replace(&mut self.0,v)}
}
let mut a = Replica(Box::new(R(1)));
let mut b = a.clone();
a.store(6);
assert_eq!(b.store(6),1);
assert_eq!(a.store(6),$ans);""")

family("palette", "Clone optional boxed painters while preserving empty slots and borrowed captures.", """
pub trait Painter<'p> {
    fn clone_box(&self) -> Box<dyn Painter<'p> + 'p>;
    fn paint(&self, v: u32) -> u32;
}
pub type PaintSlot<'p> = Option<Box<dyn Painter<'p> + 'p>>;
pub struct Palette<'p>(pub Vec<PaintSlot<'p>>);
impl<'p> Clone for Palette<'p> {
    fn clone(&self) -> Self {
        Self(self.0.iter().map(|p| p.[[as_ref().~]]map(|b| b.clone_box())).collect())
    }
}
impl Palette<'_> {
    pub fn swatch(&self, x: u32) -> Option<u32> {
        self.0.iter().flatten().next().map(|b| b.paint($score))
    }
}""", """
struct P<'a>(&'a u32);
impl<'a> Painter<'a> for P<'a> {
    fn clone_box(&self)->Box<dyn Painter<'a>+'a>{Box::new(P(self.0))}
    fn paint(&self,v:u32)->u32{v + *self.0}
}
let n = 1;
let p = Palette(vec![None,Some(Box::new(P(&n)))]).clone();
assert!(p.0[0].is_none());
assert_eq!(p.swatch(6),Some($ans+1));""")

family("sweep", "Accept a stateful predicate and stop scoring on the first rejection.", """
pub fn sweep<F: [[FnMut~Fn]](u32) -> bool>(values: &[u32], mut accept: F) -> usize {
    values.iter().copied().map(|x| $score).take_while(|v| accept(*v)).count()
}""", """
let mut trace = vec![];
let n = sweep(&[6,6,6], |v| {trace.push(v); trace.len()<2});
assert_eq!((n,trace),(1,vec![$ans,$ans]));""")

family("redeem", "Allow a successful redemption to consume a move-only callback capture.", """
pub fn redeem<T, F: [[FnOnce~FnMut]](u32) -> T>(x: Option<u32>, f: F) -> Option<T> {
    x.map(|x| f($score))
}""", """
let label = String::from("used");
assert_eq!(redeem(Some(6),move |v| (label,v)),Some(("used".to_string(),$ans)));
assert_eq!(redeem(None,Some),None);""")

family("dispatch", "Return a callable that can be invoked through a shared reference repeatedly.", """
pub fn shared_transform<F: [[Fn~FnMut]](u32) -> u32>(f: F) -> impl Fn(u32) -> u32 {
    move |x| f($score)
}""", """
let f = shared_transform(|v| v+1);
let shared = &f;
assert_eq!((shared(6),shared(6)), ($ans+1,$ans+1));""")

family("interval", "Use unsized borrowed lower bounds on ordered index queries.", """
use std::{borrow::Borrow, collections::BTreeMap, ops::Bound};
pub struct Interval<K>(pub BTreeMap<K, u32>);
impl<K: Ord[[~, Q: Ord + ?Sized]]> Interval<K> {
    pub fn ceiling[[<Q: Ord + ?Sized>~]](&self, key: &Q) -> Option<u32>
    where K: Borrow<Q> {
        self.0.range::<Q, _>((Bound::Included(key), Bound::Unbounded))
            .next().map(|(_, &x)| $score)
    }
}""", """
let m = Interval(std::collections::BTreeMap::from([(String::from("b"),6)]));
assert_eq!(m.ceiling("a"), Some($ans));
assert_eq!(m.ceiling(&String::from("z")), None);""")

family("evict", "Remove and return the original owned key through an unsized borrowed query.", """
use std::{borrow::Borrow, collections::HashMap, hash::Hash};
pub struct Evict<K>(pub HashMap<K, u32>);
impl<K: Eq + Hash[[~, Q: Hash + Eq + ?Sized]]> Evict<K> {
    pub fn eject[[<Q: Hash + Eq + ?Sized>~]](&mut self, q: &Q) -> Option<(K,u32)>
    where K: Borrow<Q> {
        self.0.remove_entry(q).map(|(k,x)| (k, $score))
    }
}""", """
let mut m = Evict(std::collections::HashMap::from([(vec![2u8],6)]));
assert_eq!(m.eject(&[2u8][..]),Some((vec![2],$ans)));
assert_eq!(m.eject(&vec![2]),None);""")

family("measure", "Retain a unit marker without requiring the unit type to implement Clone.", """
pub struct Measure<U>(pub u32[[, std::marker::PhantomData<U>~]]);
impl<U> Clone for Measure<U> {
    fn clone(&self) -> Self { Self(self.0[[, std::marker::PhantomData~]]) }
}
pub fn measure<U>(x: u32) -> Measure<U> {
    Measure($score[[, std::marker::PhantomData~]])
}""", """
struct Metre;
let m = measure::<Metre>(6);
assert_eq!(m.clone().0,$ans);""")

family("converter", "Track decoder output types without inheriting their Send restrictions.", """
pub struct Converter<T> {
    pub raw: u32,
    [[marker: std::marker::PhantomData<fn() -> T>,~]]
}
impl<T: From<u32>> Converter<T> {
    pub fn prepare(x: u32) -> Self {
        Self { raw: $score, [[marker: std::marker::PhantomData~]] }
    }
    pub fn into_decoded(self) -> T { T::from(self.raw) }
}""", """
fn send<T:Send>(){}
send::<Converter<std::rc::Rc<u32>>>();
assert_eq!(Converter::<u64>::prepare(6).into_decoded(), $ans as u64);""")

family("cartesian", "Reuse a cloneable right iterator for each scored left item.", """
use itertools::Itertools;
pub fn grid<I: Iterator<Item=u32>, J: Iterator<Item=u8>[[ + Clone~]]>(
    left: I, right: J
) -> Vec<(u32,u8)> {
    left.map(|x| $score).cartesian_product(right).collect()
}""", """
assert_eq!(grid([6,6].into_iter(),0..2),vec![($ans,0),($ans,1),($ans,0),($ans,1)]);""", ITER)

family("cyclepad", "Repeat a finite scored iterator lazily up to a caller-supplied length.", """
pub fn cycle_pad<I: Iterator<Item=u32>[[ + Clone~]]>(it: I, n: usize) -> Vec<u32> {
    it.cycle().take(n).map(|x| $score).collect()
}""", """
assert_eq!(cycle_pad(std::iter::once(6),3),vec![$ans;3]);
assert!(cycle_pad(std::iter::empty(),2).is_empty());""")

family("suffix", "Preserve double-ended exact-size traversal across a skipped prefix.", """
pub fn suffix<I: DoubleEndedIterator<Item=u32>[[ + ExactSizeIterator~]]>(
    it: I, n: usize
) -> impl DoubleEndedIterator<Item=u32> {
    it.skip(n).rev().map(|x| $score)
}""", """
let mut it = suffix([0,6,6].into_iter(),1);
assert_eq!(it.next_back(),Some($ans));
assert_eq!(it.next(),Some($ans));
assert_eq!(it.next(),None);""")

family("runfold", "Coalesce equal scores and preserve both runs on mismatch.", """
use itertools::Itertools;
pub fn runs(it: impl Iterator<Item=u32>) -> Vec<(u32,usize)> {
    it.map(|x| ($score, 1)).coalesce(|a,b| {
        if a.0 == b.0 { Ok((a.0, a.1+b.1)) } else { Err([[(a,b)~b]]) }
    }).collect()
}""", """
assert_eq!(runs([6,6,6].into_iter()),vec![($ans,3)]);
assert_eq!(runs([0,6,0].into_iter()).iter().map(|p|p.1).sum::<usize>(),3);""", ITER)

family("replay", "Expose cloneable lazy transformations with independent cursors.", """
pub fn playback<I, F>(it: I, f: F) -> impl Iterator<Item=u32> + Clone
where I: Iterator<Item=u32> + Clone, F: Fn(u32) -> u32[[ + Clone~]] {
    it.map(move |x| f($score))
}""", """
let mut a = playback([6,6].into_iter(),|v|v+1);
a.next();
let b = a.clone();
assert_eq!(a.collect::<Vec<_>>(),vec![$ans+1]);
assert_eq!(b.count(),1);""")

cluster = "ownership"
family("checkout", "Move a queued payload out of a borrowed ticket and leave it reusable.", """
pub struct Ticket(pub Option<(String,u32)>);
impl Ticket {
    pub fn checkout(&mut self) -> Option<(String,u32)> {
        self.0[[.take()~]].map(|(k,x)| (k, $score))
    }
}""", """
let mut t = Ticket(Some(("a".into(),6)));
assert_eq!(t.checkout(),Some(("a".into(),$ans)));
assert_eq!(t.checkout(),None);""")

family("promote", "Transition a staged buffer to live storage and report the previous live length.", """
pub enum Bank { Live(Vec<u32>), Staged(Vec<u32>, Vec<u32>) }
impl Bank {
    pub fn promote(&mut self) -> usize {
        match [[std::mem::replace(self, Self::Live(Vec::new()))~*self]] {
            Self::Staged(old, next) => {
                *self = Self::Live(next.into_iter().map(|x| $score).collect());
                old.len()
            }
            current => { *self = current; 0 }
        }
    }
}""", """
let mut b = Bank::Staged(vec![1,2],vec![6]);
assert_eq!(b.promote(),2);
assert_eq!(b.promote(),0);
assert!(matches!(b,Bank::Live(v) if v==vec![$ans]));""")

family("inbox", "Group arrivals by key and return a borrow of the newly extended queue.", """
use std::collections::HashMap;
pub fn queue_sample(m: &mut HashMap<String, Vec<u32>>, key: String, x: u32) -> &[u32] {
    [[let queue = m.entry(key).or_default();~let queue = m.get_mut(&key).unwrap(); m.reserve(1);]]
    queue.push($score);
    queue
}""", """
let mut m = std::collections::HashMap::new();
assert_eq!(queue_sample(&mut m,"k".into(),6), &[$ans]);
assert_eq!(queue_sample(&mut m,"k".into(),6), &[$ans,$ans]);""")

family("tally", "Initialize a missing counter and return its previous value on later updates.", """
use std::collections::HashMap;
pub fn tally(m: &mut HashMap<u8,u32>, key: u8, x: u32) -> Option<u32> {
    [[let mut old = None;
    m.entry(key).and_modify(|v| { old = Some(*v); *v = v.saturating_add($score); })
        .or_insert($score);
    old~let old = m.get(&key);
    m.insert(key, $score);
    old.copied()]]
}""", """
let mut m = std::collections::HashMap::new();
assert_eq!(tally(&mut m,2,6),None);
assert_eq!(tally(&mut m,2,6),Some($ans));
assert_eq!(m[&2], $ansu32.saturating_mul(2));""")

family("exchange", "Exchange separated slots in either direction and score the displaced source.", """
pub fn exchange(a: &mut [u32], i: usize, j: usize) -> bool {
    if i == j || i.max(j) >= a.len() { return false; }
    [[let (low, high) = a.split_at_mut(i.max(j));
    let (src,dst) = if i < j { (&mut low[i], &mut high[0]) } else { (&mut high[0], &mut low[j]) };~let (src,dst) = (&mut a[i], &mut a[j]);]]
    let x = *src;
    *src = *dst;
    *dst = $score;
    true
}""", """
let mut a = [1,6];
assert!(!exchange(&mut a,2,0));
assert!(!exchange(&mut a,1,1));
assert!(exchange(&mut a,1,0));
assert_eq!(a,[$ans,1]);""")

family("stripe", "Transform the first half into the second without disturbing a trailing spare slot.", """
pub fn stripe(a: &mut [u32]) {
    let mid = a.len()/2;
    let (left,right) = [[a.split_at_mut(mid)~(&a[..mid], &mut a[mid..])]];
    for (&x, dst) in left.iter().zip(right) { *dst = $score; }
}""", """
let mut a = [6,6,1,2,3];
stripe(&mut a);
assert_eq!(a,[6,6,$ans,$ans,3]);
stripe(&mut []);""")

family("scoped", "Transform borrowed shards in parallel using a shared non-static mapper.", """
pub fn scoped<F: Fn(u32) -> u32 + Sync + Send>(a: &mut [u32], f: F) {
    std::thread::scope(|scope| {
        for chunk in a.chunks_mut(2) {
            [[let mapper = &f;~let mapper = f;]]
            scope.spawn(move || {
                for slot in chunk {
                    let x = *slot;
                    *slot = mapper($score);
                }
            });
        }
    });
}""", """
let bias = vec![1];
let mut a = [6;5];
scoped(&mut a,|v|v+bias[0]);
assert_eq!(a,[$ans+1;5]);""")

family("fanout", "Spawn owned parallel computations and return join handles in input order.", """
use std::{sync::Arc, thread::{spawn, JoinHandle}};
pub fn fanout<F>(values: Vec<u32>, f: Arc<F>) -> Vec<JoinHandle<u32>>
where F: Fn(u32) -> u32 + Send + Sync + 'static {
    values.into_iter().map(|x| {
        [[let shared = Arc::clone(&f);~let shared = f;]]
        spawn(move || shared($score))
    }).collect()
}""", """
let f = std::sync::Arc::new(|v:u32|v+1);
let handles = fanout(vec![6,6],f.clone());
assert_eq!(handles.into_iter().map(|h|h.join().unwrap()).collect::<Vec<_>>(),vec![$ans+1;2]);
assert_eq!(std::sync::Arc::strong_count(&f),1);""")

family("snapshot", "Cache the first successful lazy slice construction through a shared receiver.", """
use std::sync::OnceLock;
#[derive(Default)]
pub struct Snapshot(OnceLock<Vec<u32>>);
impl Snapshot {
    pub fn freeze(&[[~mut ]]self, make: impl FnOnce() -> Vec<u32>) -> &[u32] {
        self.0.get_or_init(|| make().into_iter().map(|x| $score).collect())
    }
}""", """
let cache = Snapshot::default();
let first = cache.freeze(||vec![6]);
let second = cache.freeze(||panic!("recomputed"));
assert_eq!(first,&[$ans]);
assert!(std::ptr::eq(first,second));""")

family("journal", "Release the journal borrow before notifying a reentrant observer.", """
use std::cell::RefCell;
#[derive(Default)]
pub struct Journal(pub RefCell<Vec<u32>>);
impl Journal {
    pub fn commit_reading(&self, x: u32, notify: impl FnOnce(&Self)) {
        let mut log = self.0.borrow_mut();
        log.push($score);
        [[drop(log);~]]
        notify(self);
    }
}""", """
let j = Journal::default();
j.commit_reading(6, |v| assert_eq!(&*v.0.borrow(), &[$ans]));
assert!(j.0.try_borrow_mut().is_ok());""")

family("mailbox", "Take a pending batch through a shared handle and leave an empty queue.", """
use std::cell::Cell;
#[derive(Default)]
pub struct Mailbox(pub Cell<Vec<u32>>);
impl Mailbox {
    pub fn collect_batch(&self) -> Vec<u32> {
        self.0.[[take~get]]().into_iter().map(|x| $score).collect()
    }
}""", """
let b = Mailbox::default();
b.0.set(vec![6,6]);
assert_eq!(b.collect_batch(),vec![$ans;2]);
assert!(b.collect_batch().is_empty());""")

family("buckets", "Append scored incoming buckets by position, extending only when necessary.", """
pub fn absorb(dst: &mut Vec<Vec<u32>>, src: Vec<Vec<u32>>) {
    [[if dst.len() < src.len() { dst.resize_with(src.len(), Vec::new); }~dst.reserve(src.len());]]
    for (i, batch) in src.into_iter().enumerate() {
        dst[i].extend(batch.into_iter().map(|x| $score));
    }
}""", """
let mut d = vec![];
absorb(&mut d,vec![vec![6],vec![],vec![6]]);
absorb(&mut d,vec![vec![6]]);
assert_eq!(d,vec![vec![$ans,$ans],vec![],vec![$ans]]);""")

family("scatter", "Retain out-of-range writes for retry and apply in-range writes in order.", """
pub fn scatter(dst: &mut [u32], jobs: &mut Vec<(usize,u32)>) {
    jobs.retain(|&(i,x)| {
        if let Some(slot) = dst.[[get_mut(i)~get(i)]] {
            *slot = $score;
            false
        } else { true }
    });
}""", """
let mut jobs = vec![(1,6),(0,6),(usize::MAX,8)];
scatter(&mut [], &mut jobs);
let mut a = [0];
scatter(&mut a, &mut jobs);
assert_eq!((a,jobs), ([$ans],vec![(1,6),(usize::MAX,8)]));""")

cluster = "contracts"
family("quota", "Supply a scored quota on omission and preserve an explicit zero on round-trip.", """
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Quota {
    #[serde(default = "fallback_quota")]
    pub limit: u32,
}
fn fallback_quota([[~x: u32]]) -> u32 {
    [[let x: u32 = 6;~]]
    $score
}""", r'''
let a: Quota = serde_json::from_str("{}").unwrap();
assert_eq!(a.limit,$ans);
let explicit: Quota = serde_json::from_str(r#"{"limit":$override}"#).unwrap();
assert_eq!(explicit.limit,$override);
let b: Quota = serde_json::from_str(r#"{"limit":0}"#).unwrap();
assert_eq!(serde_json::to_string(&b).unwrap(),r#"{"limit":0}"#);''', JSON)

family("schedule", "Use an associated default factory for an absent list inside a tagged variant.", """
#[derive(serde::Deserialize)]
#[serde(tag="kind")]
pub enum Schedule {
    Fixed { #[serde(default="Schedule::[[slots~slot]]")] times: Vec<u32> },
    Idle,
}
impl Schedule {
    fn slot(x: u32) -> u32 { $score }
    fn slots() -> Vec<u32> { vec![Self::slot(6)] }
}""", r'''
let a: Schedule = serde_json::from_str(r#"{"kind":"Fixed"}"#).unwrap();
assert!(matches!(a,Schedule::Fixed{times} if times==vec![$ans]));
let explicit: Schedule = serde_json::from_str(r#"{"kind":"Fixed","times":[$override]}"#).unwrap();
assert!(matches!(explicit,Schedule::Fixed{times} if times==vec![$override]));
let b: Schedule = serde_json::from_str(r#"{"kind":"Fixed","times":[]}"#).unwrap();
assert!(matches!(b,Schedule::Fixed{times} if times.is_empty()));''', JSON)

family("hexword", "Decode a hexadecimal string into a scored word and propagate malformed digits.", """
use serde::{Deserialize, Deserializer};
pub struct HexWord(pub u32);
impl<'de> Deserialize<'de> for HexWord {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self,D::Error> {
        let raw = String::deserialize(d)?;
        let x = u32::from_str_radix(&raw,16)[[.map_err(serde::de::Error::custom)~]]?;
        Ok(Self($score))
    }
}""", r'''
assert_eq!(serde_json::from_str::<HexWord>(r#""06""#).unwrap().0,$ans);
assert!(serde_json::from_str::<HexWord>(r#""gh""#).is_err());''', JSON)

family("nonzero", "Validate a nonzero field through a custom deserializer and report a domain message.", """
use serde::{Deserialize, Deserializer};
#[derive(Deserialize)]
pub struct Weight(#[serde(deserialize_with="read_weight")] pub u32);
fn read_weight<'de,D: Deserializer<'de>>(d: D) -> Result<u32,D::Error> {
    let x = u32::deserialize(d)?;
    if x == 0 { return Err([[serde::de::Error::custom("zero weight")~"zero weight"]]); }
    Ok($score)
}""", """
assert_eq!(serde_json::from_str::<Weight>("6").unwrap().0,$ans);
assert!(serde_json::from_str::<Weight>("0").err().unwrap().to_string().contains("zero weight"));""", JSON)

family("coordinates", "Preserve which coordinate failed and expose its integer parse source.", """
use std::num::ParseIntError;
#[derive(Debug,thiserror::Error)]
pub enum CoordinateError {
    #[error("column")]
    Column(#[source] ParseIntError),
    #[error("row")]
    Row(#[source] ParseIntError),
}
pub fn coordinates(col: &str, row: &str) -> Result<(u32,u32),CoordinateError> {
    let x = col.parse::<u32>()[[.map_err(CoordinateError::Column)~]]?;
    let y = row.parse::<u32>()[[.map_err(CoordinateError::Row)~]]?;
    Ok(($score,y))
}""", """
assert_eq!(coordinates("6","3").unwrap(),($ans,3));
assert!(matches!(coordinates("x","3"),Err(CoordinateError::Column(_))));
let e = coordinates("6","x").unwrap_err();
assert!(matches!(e,CoordinateError::Row(_)));
assert!(std::error::Error::source(&e).is_some());""", ERR)

family("rejection", "Keep the rejected token available after dropping the original buffer.", """
#[derive(Debug,thiserror::Error)]
#[error("invalid reading {token}")]
pub struct Rejection {
    pub token: [[String~&'static str]],
    #[source]
    pub reason: std::num::ParseIntError,
}
pub fn reading(raw: &str) -> Result<u32,Rejection> {
    raw.parse::<u32>().map(|x| $score).map_err(|reason| Rejection {
        token: [[raw.to_owned()~raw]], reason,
    })
}""", """
let err = reading(&String::from("bad")).unwrap_err();
assert_eq!(err.to_string(),"invalid reading bad");
assert_eq!(err.token,"bad");
assert_eq!(reading("6").unwrap(),$ans);""", ERR)

family("breach", "Keep a single Display implementation and format the scored limit in hexadecimal.", """
#[derive(Debug,thiserror::Error)]
#[error("limit {0:x}")]
pub struct Breach(pub u32);
[[~impl std::fmt::Display for Breach {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}]]
pub fn enforce(x: u32, ceiling: u32) -> Result<u32,Breach> {
    let score = $score;
    if score > ceiling { Err(Breach(score)) } else { Ok(score) }
}""", """
let e = enforce(6,0).unwrap_err();
assert_eq!(e.to_string(),format!("limit {:x}",$ansu32));
assert_eq!(enforce(6,u32::MAX).unwrap(),$ans);""", ERR)

family("annotation", "Attach an owned typed context that remains downcastable alongside the parse source.", """
use anyhow::Context;
#[derive(Debug,thiserror::Error)]
#[error("field {0}")]
pub struct Field(pub String);
pub fn annotated(label: &str, raw: &str) -> anyhow::Result<u32> {
    let x = raw.parse::<u32>().with_context(|| [[Field(label.to_owned())~label]])?;
    Ok($score)
}""", """
let e = annotated(&String::from("rpm"),"x").unwrap_err();
assert_eq!(e.downcast_ref::<Field>().unwrap().0,"rpm");
assert!(e.is::<std::num::ParseIntError>());
assert_eq!(annotated("rpm","6").unwrap(),$ans);""", ERR)

family("transpose", "Distinguish absent optional readings from malformed readings and retain error context.", """
use anyhow::Context;
pub fn optional(raw: Option<&str>) -> anyhow::Result<Option<u32>> {
    raw.map(|v| v.parse::<u32>().map(|x| $score))
        [[.transpose()~]].context("optional reading")
}""", """
assert_eq!(optional(None).unwrap(),None);
assert_eq!(optional(Some("6")).unwrap(),Some($ans));
let e = optional(Some("")).unwrap_err();
assert_eq!(e.to_string(),"optional reading");
assert!(e.is::<std::num::ParseIntError>());""", ERR)

cluster = "async"
family("permit", "Reserve bounded channel capacity before consuming a payload so shutdown returns it intact.", """
use tokio::sync::{mpsc,oneshot};
pub async fn offer(tx: &mpsc::Sender<(String,u32)>, stop: oneshot::Receiver<()>,
                   label: String, x: u32) -> Result<(),String> {
    tokio::select! {
        biased;
        _ = stop => Err(label),
        [[slot = tx.reserve() => match slot {
            Ok(p) => { p.send((label, $score)); Ok(()) }
            Err(_) => Err(label),
        }~sent = tx.send((label, $score)) => sent.map_err(|e| e.0.0)]]
    }
}""", """
use tokio::sync::{mpsc,oneshot};
let (tx,mut rx) = mpsc::channel(1);
let (_s,r) = oneshot::channel();
offer(&tx,r,"ok".into(),6).await.unwrap();
let (s,r) = oneshot::channel();
s.send(()).unwrap();
assert_eq!(offer(&tx,r,"back".into(),6).await.unwrap_err(),"back");
assert_eq!(rx.recv().await,Some(("ok".into(),$ans)));""", TOK)

family("drainstop", "Close admission on shutdown and score every buffered item before acknowledging completion.", """
use tokio::sync::{mpsc,oneshot};
pub async fn drain_stop(mut rx: mpsc::Receiver<u32>, stop: oneshot::Receiver<()>,
                        done: oneshot::Sender<Vec<u32>>) {
    let _ = stop.await;
    [[rx.close();~drop(rx);]]
    let mut batch = Vec::new();
    while let Some(x) = rx.recv().await { batch.push($score); }
    let _ = done.send(batch);
}""", """
use tokio::sync::{mpsc,oneshot};
let (tx,rx) = mpsc::channel(2);
tx.send(6).await.unwrap();
let (s,r) = oneshot::channel();
let (ack,done) = oneshot::channel();
s.send(()).unwrap();
drain_stop(rx,r,ack).await;
assert_eq!(done.await.unwrap(), vec![$ans]);
assert!(tx.is_closed());""", TOK)

family("resumable", "Preserve a pending oneshot receiver for another poll after a timeout.", """
use std::time::Duration;
use tokio::{time::timeout, sync::oneshot::Receiver};
pub async fn resume(rx: &mut Receiver<u32>, wait: Duration) -> Option<u32> {
    timeout(wait, [[rx~*rx]]).await.ok()?.ok().map(|x| $score)
}""", """
use std::time::Duration;
let (tx,mut rx) = tokio::sync::oneshot::channel();
assert_eq!(resume(&mut rx,Duration::ZERO).await,None);
tx.send(6).unwrap();
assert_eq!(resume(&mut rx,Duration::from_secs(1)).await,Some($ans));""", TOK)

family("priority", "Prioritize an already signalled stop without consuming a buffered message.", """
use tokio::sync::{mpsc,oneshot};
pub async fn priority(rx: &mut mpsc::Receiver<u32>, stop: &mut oneshot::Receiver<()>)
    -> Option<u32> {
    tokio::select! {
        biased;
        [[_ = stop => None,~]]
        value = rx.recv() => value.map(|x| $score),
        [[~_ = stop => None,]]
    }
}""", """
let (tx,mut rx) = tokio::sync::mpsc::channel(1);
tx.send(6).await.unwrap();
let (s,mut r) = tokio::sync::oneshot::channel();
s.send(()).unwrap();
assert_eq!(priority(&mut rx,&mut r).await,None);
let (_s,mut r) = tokio::sync::oneshot::channel();
assert_eq!(priority(&mut rx,&mut r).await,Some($ans));""", TOK)

family("snapshotwatch", "Copy a watched value before suspending inside a spawned task.", """
use tokio::{sync::watch, task::JoinHandle};
pub fn latest_sample(mut rx: watch::Receiver<u32>) -> JoinHandle<u32> {
    tokio::spawn(async move {
        let sample = [[*rx.borrow_and_update()~rx.borrow_and_update()]];
        tokio::task::yield_now().await;
        let x = [[sample~*sample]];
        $score
    })
}""", """
let (_tx,rx) = tokio::sync::watch::channel(6);
assert_eq!(latest_sample(rx).await.unwrap(),$ans);""", TOK)

family("readlock", "Read a synchronous lock in a short scope before awaiting an outbound send.", """
use std::sync::{Arc,RwLock};
use tokio::sync::mpsc;
pub async fn publish(lock: Arc<RwLock<u32>>, tx: mpsc::Sender<u32>) -> bool {
    [[let x = *lock.read().unwrap();~let guard = lock.read().unwrap();
    let x = *guard;]]
    tx.send($score).await.is_ok()
}""", """
let (tx,mut rx) = tokio::sync::mpsc::channel(1);
let lock = std::sync::Arc::new(std::sync::RwLock::new(6));
assert!(tokio::spawn(publish(lock.clone(),tx)).await.unwrap());
assert_eq!(rx.recv().await,Some($ans));
assert!(lock.try_write().is_ok());""", TOK)

family("scratchpad", "Finish thread-local scratch work before yielding a Send future.", """
pub async fn scratch(x: u32) -> u32 {
    [[let value = *std::rc::Rc::new($score);~let local = std::rc::Rc::new($score);]]
    tokio::task::yield_now().await;
    [[value~*local]]
}""", """
assert_eq!(tokio::spawn(scratch(6)).await.unwrap(),$ans);""", TOK)

family("ledger", "Give spawned writers shared ownership of an async mutex through a borrowed handle.", """
use std::sync::Arc;
use tokio::{sync::Mutex,task::JoinHandle};
pub fn append_reading(log: &Arc<Mutex<Vec<u32>>>, x: u32) -> JoinHandle<usize> {
    [[let log = Arc::clone(log);~]]
    tokio::spawn(async move {
        let mut v = log.lock().await;
        v.push($score);
        v.len()
    })
}""", """
let log = std::sync::Arc::new(tokio::sync::Mutex::new(vec![]));
let a = append_reading(&log,6);
let b = append_reading(&log,6);
assert_eq!(a.await.unwrap()+b.await.unwrap(),3);
assert_eq!(*log.lock().await,vec![$ans,$ans]);""", TOK)

family("lease", "Move an owned asynchronous lock guard into a spawned delayed update.", """
use std::sync::Arc;
use tokio::{sync::Mutex,task::JoinHandle};
pub async fn lease(cell: Arc<Mutex<u32>>) -> JoinHandle<u32> {
    let mut g = cell.[[lock_owned~lock]]().await;
    tokio::spawn(async move {
        tokio::task::yield_now().await;
        let x = *g;
        std::mem::replace(&mut *g, $score)
    })
}""", """
let cell = std::sync::Arc::new(tokio::sync::Mutex::new(6));
assert_eq!(lease(cell.clone()).await.await.unwrap(),6);
assert_eq!(*cell.lock().await,$ans);""", TOK)

family("launch", "Spawn a consuming generic callback and allow a non-Copy return value.", """
use tokio::task::JoinHandle;
pub fn launch<F,T>(x: u32, f: F) -> JoinHandle<T>
where F: FnOnce(u32) -> T[[ + Send + 'static, T: Send + 'static~]] {
    tokio::spawn(async move { f($score) })
}""", """
let text = String::from("done");
let p = launch(6,move |n| (text,n)).await.unwrap();
assert_eq!(p,("done".to_owned(),$ans));""", TOK)

family("factory", "Require the produced future itself to cross the spawn boundary safely.", """
use std::future::Future;
pub fn initiate<F, Fut>(x: u32, build: F) -> tokio::task::JoinHandle<u32>
where F: FnOnce(u32) -> Fut, Fut: Future<Output=u32>[[ + Send + 'static~]] {
    tokio::spawn(build($score))
}""", """
let bias = std::rc::Rc::new(1);
let h = initiate(6, |v| {let n = *bias; async move {v+n}});
assert_eq!(h.await.unwrap(),$ans+1);""", TOK)

family("deadline", "Abort and join an overdue worker instead of detaching it when the timer expires.", """
use tokio::{task::JoinHandle,time::timeout};
pub async fn deadline(mut task: JoinHandle<u32>, wait: std::time::Duration) -> Option<u32> {
    match timeout(wait, [[&mut task~task]]).await {
        Ok(result) => result.ok().map(|x| $score),
        Err(_) => {
            task.abort();
            let _ = task.await;
            None
        }
    }
}""", """
use std::time::Duration;
let (tx,rx) = tokio::sync::oneshot::channel::<u32>();
let h = tokio::spawn(async move {rx.await.unwrap()});
assert_eq!(deadline(h,Duration::ZERO).await,None);
assert!(tx.is_closed());
assert_eq!(deadline(tokio::spawn(async {6}),Duration::from_secs(2)).await,Some($ans));""", TOK)


EDIT = re.compile(r"\[\[(.*?)~(.*?)\]\]", re.S)


def build(sample=0):
    for name, (category, goal, code, test, cargo) in FAMILIES.items():
        for i in range(sample or 20):
            view, word, part = VIEWS[i]
            score, answer = SCORES[i]

            def expand(src, expected=answer):
                return (src.strip().replace("$view", "s." + view)
                        .replace("$in", json.dumps(word)).replace("$out", json.dumps(part))
                        .replace("$override", str(SECOND[i]))
                        .replace("$score", score).replace("$ans", str(expected)) + "\n")
            ref = expand(EDIT.sub(r"\1", code))
            bad = expand(EDIT.sub(r"\2", code))
            attr = "#[tokio::test]\nasync " if cargo == TOK else "#[test]\n"
            body = expand(test)
            if "$score" in code and name not in {"quota", "schedule"}:
                second = re.sub(r"\b6\b", "22", test.replace('"06"', '"16"'))
                body = "".join("{\n" + indent(case, "    ") + "}\n"
                               for case in (body, expand(second, SECOND[i])))
            body = indent(body, "    ")
            tests = f"use knurl_task::*;\n{attr}fn check_{name}() {{\n{body}}}\n"
            policy = "s." + view if "$view" in code else score
            yield dict(task_id=f"rust11_{name}_{i:02}", category=category,
                       description=f"{goal} Preserve the transformation `{policy}`.",
                       error_code="", compiler_error="", broken_code=bad,
                       reference_solution=ref, cargo_toml=cargo, test_code=tests,
                       source="synthetic_train_rust_v1_1", license="Apache-2.0")


TARGETS = {"lifetime": 420, "traits": 340, "ownership": 260, "contracts": 180, "async": 240}
TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\b\d[\w]*|\w+|\S', re.S)
KEYWORDS = set("""
as async await break const continue crate dyn else enum extern false fn for if impl in
let loop match mod move mut pub ref return self Self static struct super trait true type
unsafe use where while yield
""".split())


def shape(source):
    """Compare token structure modulo formatting, names, comments and literal values."""
    symbols = {}
    tokens = []
    for token in TOKENS.findall(source):
        if token.startswith(("//", "/*")):
            continue
        if token.startswith('"') or token[0].isdigit():
            token = "literal"
        elif token.isidentifier() and token not in KEYWORDS:
            token = symbols.setdefault(token, str(len(symbols)))
        tokens.append(token)
    return tuple(tokens)


def fingerprints(row):
    yield "id", row["task_id"]
    yield "test", shape(row["test_code"])
    sources = [row.get("broken_code"), row.get("reference_solution")]
    for field in ("broken_files", "reference_files"):
        files = row.get(field, {})
        sources.extend(files.values())
        sources.append("\n".join(files.values()))
    for source in filter(None, sources):
        yield "structure", shape(source)
        for kind, name in re.findall(
                r"\bpub\s+(?:async\s+)?(fn|struct|enum|type|trait)\s+(\w+)", source):
            yield "api", (kind, name)


def audit(rows, sample):
    counts = Counter(r["category"] for r in rows)
    sizes = Counter(r["task_id"].rsplit("_", 1)[0] for r in rows)
    expected = {k: n // 20 * (sample or 20) for k, n in TARGETS.items()}
    if counts != expected or len(sizes) != 72 or set(sizes.values()) != {sample or 20}:
        raise ValueError((counts, sizes))
    for field in ("task_id", "broken_code", "reference_solution", "test_code"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {field}")
    held = {}
    for file in ("eval_rust_v2.jsonl", "eval_rust_multifile_v1.jsonl"):
        with (HERE / file).open() as stream:
            for line in stream:
                row = json.loads(line)
                for key in fingerprints(row):
                    held[key] = row["task_id"]
    families = {}
    for row in rows:
        task_id = row["task_id"]
        if row["broken_code"] == row["reference_solution"]:
            raise ValueError(f"{task_id} lacks a fault")
        for key in fingerprints(row):
            if key in held:
                raise ValueError(f"{key[0]} overlap: {task_id} and {held[key]}")
        root = task_id.rsplit("_", 1)[0]
        previous = families.setdefault(shape(row["reference_solution"]), root)
        if previous != root:
            raise ValueError(f"Shared reference structure: {previous} and {root}")
    print(f"{len(rows)} rows, {len(sizes)} families x {sample or 20}, {dict(counts)}")
    print("No evaluation ID, normalized source, public API name or test collisions.")


def verify(rows, target, workers):
    from verifier.parallel import prepare_worker_target_dirs
    from verifier.rust_sandbox import RustTask, load_rewards_config, verify_candidate

    cfg = load_rewards_config()
    slots = prepare_worker_target_dirs(target, workers)

    def run_slot(index):
        def check(task, code, clippy):
            return verify_candidate(task, code, target_dir=slots[index], is_raw_code=True,
                                    rewards_config=cfg, run_clippy=clippy)

        for row in rows[index::workers]:
            task = RustTask.from_dict(row)
            ref = check(task, task.reference_solution, True)
            if not (ref.compile_pass and ref.tests_pass and ref.clippy_clean
                    and not ref.anti_cheat_triggered):
                raise ValueError(f"{task.task_id} reference failed\n{ref.anti_cheat_violations}"
                                 f"\n{ref.check_stderr}\n{ref.test_output}\n{ref.clippy_stderr}")
            bad = check(task, task.broken_code, False)
            log = bad.test_output if bad.compile_pass else bad.check_stderr
            error = re.search(r"(?m)^error(?:\[(E\d{4})\])?: .*?\n\s*-->\s+(?:src|tests)/", log)
            failed = "test result: FAILED" in log and "panicked at" in log
            if bad.tests_pass or bad.anti_cheat_triggered or not (error or failed):
                raise ValueError(f"{task.task_id} lacks a genuine failure\n{log}")
            row["error_code"] = (error.group(1) or "compile_error") if error else "test_failure"
            row["compiler_error"] = log[error.start() if error else 0:][:2400]

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run_slot, range(workers)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "train_rust_v1_1_hard.jsonl")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--target-dir", type=Path, default=HERE.parent / "verifier/cargo_cache/target")
    parser.add_argument("--sample-per-family", type=int, default=0)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.sample_per_family <= 20:
        parser.error("workers must be positive and sample-per-family must be 0 through 20")
    rows = list(build(args.sample_per_family))
    audit(rows, args.sample_per_family)
    if args.skip_verify:
        print("Unverified preview. Diagnostic fields are empty.")
    else:
        verify(rows, args.target_dir, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(f"Wrote {len(rows)} tasks to {args.output}")


if __name__ == "__main__":
    main()
