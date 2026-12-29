"""Stateful modules with hand-derived example traces, independent of the implementation."""

from textwrap import dedent, indent


def scenarios(size, p):
    # Keep refill rates smaller than the bucket so each policy is observable.
    k = size + 3
    yield (
        "token_bucket",
        f"Report accepted request indices. Start with {k} tokens, refill {p} per "
        f"elapsed tick up to {k}. Requests are sorted (tick, cost) pairs starting at tick zero or later.",
        f"""
        tokens = {k}
        last = 0
        accepted = []
        for i, (tick, cost) in enumerate(events):
            tokens = min({k}, tokens + (tick - last) * {p})
            last = tick
            if tokens >= cost:
                accepted.append(i)
                tokens -= cost
        return accepted
        """,
        [(">= cost", "> cost", "rejects exact spends"),
         ("tokens -= cost", "tokens -= 0", "forgets consumption"),
         ("tick - last", "last - last", "no refill")],
        [([], []), ([(0, k), (0, 1)], [0]), ([(0, k), (1, min(k,p))], [0, 1]),
         ([(0, k+1), (0, 1)], [1]), ([(0,k), (8,k+1), (8,k)], [0,2])],
    )
    k = size
    yield (
        "lru_cache",
        f"Charge {p} per miss in a {k}-entry least-recently-used cache. Return "
        "total charge and final keys in eviction order. Each event is one key.",
        f"""
        keys = []
        bill = 0
        for key in events:
            if key in keys:
                keys.remove(key)
            else:
                bill += {p}
                if len(keys) == {k}:
                    keys.pop(0)
            keys.append(key)
        return bill, keys
        """,
        [("pop(0)", "pop()", "evicts newest"),
         ("keys.remove(key)", "continue", "hits don't refresh order"),
         ("bill +=", "bill =", "overwrites bill")],
        [([], (0, [])), ([1, 1], (p, [1])), ([1, 2, 1], (2*p, [2, 1])),
         (list(range(k+1)), ((k+1)*p, list(range(1,k+1)))),
         (list(range(k))+[0,k], ((k+1)*p, list(range(2,k))+[0,k]))],
    )
    yield (
        "debt_ledger",
        f"Apply signed amounts to a zero balance. Charge {p} only on crossing "
        f"below -{k} from at or above it. Return final balance and total fees.",
        f"""
        balance = fees = 0
        for amount in events:
            old = balance
            balance += amount
            if old >= -{k} and balance < -{k}:
                balance -= {p}
                fees += {p}
        return balance, fees
        """,
        [("balance <", "balance <=", "charges at boundary"),
         (f"old >= -{k}", "True", "charges while already below"),
         ("fees +=", "fees =", "loses repeated fees")],
        [([], (0,0)), ([-k], (-k,0)), ([-k,-1], (-k-1-p,p)),
         ([-k-1,-1], (-k-2-p,p)), ([-k-1,1+p,-1], (-k-1-p,2*p))],
    )
    yield (
        "run_encoder",
        f"Encode consecutive equal symbols as (symbol, length + {p}) pairs. "
        f"Split runs into chunks of at most {k}, longest first.",
        f"""
        chunks = []
        start = 0
        while start < len(events):
            end = start + 1
            while end < len(events) and end - start < {k} and events[end] == events[start]:
                end += 1
            chunks.append((events[start], end - start + {p}))
            start = end
        return chunks
        """,
        [("end - start <", "end - start <=", "one extra symbol per chunk"),
         ("events[end] ==", "events[end] !=", "merges distinct symbols"),
         (f"start + {p}))", "start))", "missing length bias")],
        [("", []), ("zz", [("z",2+p)]), ("ab", [("a",1+p), ("b",1+p)]),
         ("x"*(k+1), [("x",k+p), ("x",1+p)]),
         ("a"*(2*k)+"b", [("a",k+p), ("a",k+p), ("b",1+p)])],
    )
    yield (
        "weighted_ballot",
        f"Count the first {k} votes per candidate, each worth {p} for a "
        "premium vote or one otherwise. Return alphabetically sorted tied winners and "
        "the winning score. Each event is (name, premium).",
        f"""
        seen = {{}}
        scores = {{}}
        for name, premium in events:
            count = seen.get(name, 0)
            if count < {k}:
                scores[name] = scores.get(name, 0) + ({p} if premium else 1)
                seen[name] = count + 1
        best = max(scores.values(), default=0)
        return sorted(name for name in scores if scores[name] == best), best
        """,
        [("count <", "count <=", "counts extra vote"),
         ("sorted(name", "list(name", "ties in encounter order"),
         ("else 1", "else 0", "drops ordinary points")],
        [([], ([],0)), ([("z",False)], (["z"],1)), ([("b",1), ("a",1)], (["a","b"],p)),
         ([("a",0)]*(k+1), (["a"],k)), ([("a",1)]*k+[("b",0)], (["a"],k*p))],
    )
    yield (
        "parcel_packing",
        f"Use first-fit packing into bins of size {k}. Reject oversized parcels. "
        f"Return shipping at {p} per used bin, unused capacities in creation order, and rejection count. Weights are positive.",
        f"""
        space = []
        rejected = 0
        for weight in events:
            if weight > {k}:
                rejected += 1
                continue
            for index, room in enumerate(space):
                if room >= weight:
                    space[index] -= weight
                    break
            else:
                space.append({k} - weight)
        return len(space) * {p}, space, rejected
        """,
        [("weight >", "weight >=", "rejects a full bin"),
         ("room >=", "room >", "misses exact fit"),
         ("rejected +=", "rejected =", "undercounts rejects")],
        [([], (0,[],0)), ([k], (p,[0],0)), ([1,k-1], (p,[0],0)),
         ([k+1,k+2,1], (p,[k-1],2)), ([k-1,k,1], (2*p,[0,0],0))],
    )
    yield (
        "ticket_pool",
        f"Return sold ticket numbers and sorted free tickets. Allocate the lowest free "
        f"number on None, ignore exhausted requests, and return numbers on integer events. "
        f"Use {k} tickets starting at {p}. Ignore invalid returns.",
        f"""
        pool = set(range({p}, {p+k}))
        free = pool.copy()
        sold = []
        for event in events:
            if event is None and free:
                number = min(free)
                sold.append(number)
                free.remove(number)
            elif event in pool:
                free.add(event)
        return sold, sorted(free)
        """,
        [("min(free)", "max(free)", "allocates highest"),
         ("event in pool", "event in free", "ignores returns"),
         ("event in pool", "event is not None", "allows unknown numbers")],
        [([], ([],list(range(p,p+k)))), ([None], ([p],list(range(p+1,p+k)))),
         ([None,p,p,None], ([p,p],list(range(p+1,p+k)))),
         ([0,None], ([p],list(range(p+1,p+k)))),
         ([None]*(k+1), (list(range(p,p+k)),[]))],
    )
    yield (
        "trend_alarm",
        f"Emit zero-based indices for every {k} consecutive readings at least {p}. "
        "Reset after an alarm or a low value.",
        f"""
        streak = 0
        alarms = []
        for i, reading in enumerate(events):
            if reading >= {p}:
                streak += 1
            else:
                streak = 0
            if streak == {k}:
                alarms.append(i)
                streak = 0
        return alarms
        """,
        [("reading >=", "reading >", "excludes threshold"),
         ("else:\n            streak = 0", "else:\n            continue", "ignores gaps"),
         ("append(i)\n            streak = 0", "append(i)", "never rearms")],
        [([], []), ([p]*k,[k-1]), ([p]*(k-1)+[p-1,p],[]),
         ([p+1]*(2*k),[k-1,2*k-1]), ([0]+[p]*(k+1),[k])],
    )
    yield (
        "staircase_fares",
        f"Price positive distances in order. First {k} cumulative units cost {p} each, "
        "remaining units cost twice as much. Return per-trip charges.",
        f"""
        left = {k}
        charges = []
        for distance in events:
            base = min(distance, left)
            charges.append((base + 2 * (distance - base)) * {p})
            left -= base
        return charges
        """,
        [("left -=", "left +=", "replenishes cheap units"),
         ("2 * (distance", "3 * (distance", "triples excess"),
         ("min(distance", "max(distance", "wrong cheap quantity")],
        [([], []), ([1],[p]), ([k,1],[k*p,2*p]),
         ([k+1],[(k+2)*p]), ([1,k,k],[p,(k+1)*p,2*k*p])],
    )
    yield (
        "auction_book",
        f"Each event is a bid by a different bidder. Return the earliest highest bidder "
        f"index and price. Reserve {k}, price the second-highest bid plus {p} clamped between "
        "reserve and winning bid. Use reserve alone if only one bid. Return None if unsold.",
        f"""
        if not events or max(events) < {k}:
            return None
        order = sorted(range(len(events)), key=events.__getitem__, reverse=True)
        winner = order[0]
        price = {k}
        if len(order) > 1:
            price = max(price, events[order[1]] + {p})
        return winner, min(price, events[winner])
        """,
        [("max(events) <", "max(events) <=", "excludes reserve"),
         ("min(price", "max(price", "violates bid cap"),
         (f"+ {p}", "+ 0", "no increment")],
        [([],None), ([k],(0,k)), ([k-1,k-1],None), ([k+1,k+1],(0,k+1)),
         ([k,k+p+4,k+1],(1,k+1+p)), ([0,k+9],(1,max(k,p)))],
    )
    # Keep occupied spans distinct across cleanup policies.
    k = 4 * (size - 2) + 2
    yield (
        "reservation_calendar",
        f"Process requested start times in input order. Each accepted booking occupies "
        f"{k} ticks plus {p} ticks of cleanup. Return accepted starts in request order. "
        "Allow back-to-back bookings and reject conflicts.",
        f"""
        starts = []
        for time in events:
            if all(abs(other - time) >= {k} + {p} for other in starts):
                starts.append(time)
        return starts
        """,
        [(">=", ">", "forbids adjacent slots"),
         (f"+ {p}", "+ 0", "ignores cleanup"),
         ("abs(other - time)", "(time - other)", "rejects earlier requests")],
        [([],[]), ([1,1],[1]), ([0,k+p],[0,k+p]), ([0,k],[0]),
         ([k+p,0,k+p+1,2*(k+p)],[k+p,0,2*(k+p)])],
    )
    k = size
    yield (
        "loyalty_points",
        f"Every {k} stamps earns {p} credits. Positive events grant stamps and zero "
        "redeems one available credit. Return leftover stamps, unspent credits and redemption indices.",
        f"""
        stamps = credits = 0
        redeemed = []
        for i, amount in enumerate(events):
            if amount:
                batches, stamps = divmod(stamps + amount, {k})
                credits += batches * {p}
            elif credits > 0:
                credits -= 1
                redeemed.append(i)
        return stamps, credits, redeemed
        """,
        [("stamps + amount", "amount", "drops carry"),
         ("credits +=", "credits =", "replaces credits"),
         ("credits > 0", "credits >= 0", "overdraft")],
        [([], (0,0,[])), ([0],(0,0,[])), ([1,k-1,0],(0,p-1,[2])),
         ([k,k],(0,2*p,[])), ([2*k+1,0,0],(1,2*p-2,[1,2]))],
    )


def suite(name, cases, style):
    lines = [f"from solution import {name}"]
    labels = ("empty", "baseline", "edge", "sequence", "interaction", "floor")
    for i, (events, expected) in enumerate(cases):
        if i < 2 or style & 4:
            lines.extend(["", "", f"def test_{labels[i]}():"])
        call = f"{name}({events!r})"
        if style & 1:
            lines.append(f"    result = {call}")
            call = "result"
        if style & 2:
            lines.append(f"    assert {expected!r} == {call}")
        else:
            lines.append(f"    assert {call} == {expected!r}")
    return "\n".join(lines) + "\n"


def tasks():
    for variant in range(16):
        k, p = 2 + variant // 4, 1 + variant % 4
        for name, description, body, edits, cases in scenarios(k, p):
            code = f"def {name}(events):\n" + indent(dedent(body).strip(), "    ") + "\n"
            yield name, variant, description, code, edits, suite(name, cases, variant % 8)
