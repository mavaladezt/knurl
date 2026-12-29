# Rattle and AnTT proof reference (v1)

## AnTT proof bindings

AnTT binds proofs directly with `= <tactic>` and has no `by` keyword.
Repeat the declared name on the definition line and bind explicit arguments
and hypotheses in order on the left of `=`. Check the module's imports and
aliases to see which tactics are in scope.

- `auto` performs general proof search.
- `grind_qf` handles quantifier-free goals.
- `simp` and `rewrite` simplify expressions and apply equalities.
- `intro`, `cases`, and `split` introduce assumptions or break goals into parts.

## Rattle source and contracts

Preserve signatures, bounds, attributes, and contracts unless the task asks
you to change them.

- Check visibility, generic parameters, reference mutability, and return types.
- Keep attributes such as `#![targets(...)]` and `#[total]` attached to their
  original declarations. When plain Rattle is requested, remove
  `#![dialect(Rust)]` if present. Do not introduce `#[unconfined]` to avoid
  verification.
- Contracts use braces, as in `requires { condition }` and
  `ensures { result ≡ expression }`. Preserve required contracts. Do not
  strengthen preconditions or weaken postconditions to make a proof pass.

Return only the complete requested file in one fenced block, tagged `rattle`
for `lib.rt` or `antt` for an AnTT file. Leave read-only files unchanged.
