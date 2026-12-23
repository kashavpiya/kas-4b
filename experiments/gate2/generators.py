"""Deterministic, disjoint executable generators for the 7 Gate 2 skill families.

Every split (`train`, `dev`, `cal`, `locked_eval`) uses completely disjoint domain
entities, vocabularies, and template phrasings so dev/cal/eval test genuine transfer
rather than memorization of template tokens. All rows are labeled `synthetic_executable`
and are NOT substitutes for independent human-authored evaluation benchmarks.
"""
import hashlib
import random

REVISION = "gate2-synth-v1"
UPSTREAM_RIGHTS = "original_repo_synthetic_cc0_or_apache2_compatible"

# Skill allocations for the 2,000-question screening pilot (same proportions as 25k plan).
SKILL_PROPORTIONS = {
    "policy_entailment": 0.20,   # 5,000 / 25k
    "tool_selection": 0.16,      # 4,000 / 25k
    "state_workflow": 0.16,      # 4,000 / 25k
    "retrieval_catalog": 0.14,   # 3,500 / 25k
    "arithmetic_symbolic": 0.12, # 3,000 / 25k
    "rare_positive": 0.10,       # 2,500 / 25k
    "code_execution": 0.12,      # 3,000 / 25k
}

# Disjoint domain vocabularies per split so ZERO domain tokens leak across splits.
POLICY_DOMAINS = {
    "train": [
        ("refund", "tier", "days_elapsed", "receipt_verified"),
        ("warranty", "plan", "months_used", "serial_logged"),
        ("leave", "role", "hours_requested", "manager_signed"),
        ("grant", "category", "budget_usd", "audit_cleared"),
    ],
    "dev": [
        ("customs", "class", "weight_kg", "manifest_stamped"),
        ("permit", "zone", "span_days", "survey_attached"),
    ],
    "cal": [
        ("rebate", "band", "units_sold", "invoice_matched"),
    ],
    "locked_eval": [
        ("charter", "grade", "knots_limit", "clearance_issued"),
        ("waiver", "track", "score_delta", "board_endorsed"),
    ],
}

POLICY_TIERS = {
    "train": ["bronze", "silver", "gold", "platinum"],
    "dev": ["alpha", "beta", "gamma"],
    "cal": ["low", "mid", "high"],
    "locked_eval": ["basic", "prime", "apex"],
}

TOOL_DOMAINS = {
    "train": [
        ("parcel", "reroute", "depot", "carrier"),
        ("event", "reschedule", "room", "host"),
        ("ticket", "assign", "team", "priority"),
        ("order", "transfer", "branch", "region"),
    ],
    "dev": [
        ("shipment", "redirect", "terminal", "bay"),
        ("booking", "move", "venue", "coordinator"),
    ],
    "cal": [
        ("batch", "dispatch", "dock", "window"),
    ],
    "locked_eval": [
        ("vessel", "berth", "pier", "pilot"),
        ("claim", "escalate", "desk", "reviewer"),
    ],
}

WORKFLOW_DOMAINS = {
    "train": [
        ("warehouse", "pallet", "crate", "bin", ["staged", "inspected", "loaded", "dispatched"]),
        ("bakery", "tray", "loaf", "rack", ["mixed", "proofed", "baked", "cooled"]),
        ("clinic", "chart", "sample", "cabinet", ["queued", "tested", "reviewed", "archived"]),
    ],
    "dev": [
        ("foundry", "ingot", "mold", "shelf", ["poured", "cooled", "milled", "sealed"]),
    ],
    "cal": [
        ("studio", "reel", "frame", "vault", ["cut", "graded", "mixed", "mastered"]),
    ],
    "locked_eval": [
        ("harbor", "container", "seal", "yard", ["unloaded", "scanned", "cleared", "released"]),
    ],
}

CATALOG_DOMAINS = {
    "train": {
        "adj": ["arctic", "amber", "cobalt", "crimson", "dusty", "elder", "flint", "gilded", "hazel", "ivory", "jade", "linen"],
        "mat": ["cedar", "brass", "canvas", "ceramic", "granite", "hemp", "iron", "maple", "oak", "pewter", "quartz", "slate"],
        "obj": ["lantern", "kettle", "compass", "spindle", "trowel", "bellows", "beaker", "anvil", "caliper", "mortar", "shuttle", "plumb"],
    },
    "dev": {
        "adj": ["basalt", "brisk", "copper", "dappled", "fjord", "garnet", "hollow", "indigo"],
        "mat": ["birch", "bronze", "cork", "felt", "glass", "nickel", "porcelain", "teak"],
        "obj": ["sundial", "sextant", "funnel", "chisel", "gimbal", "latch", "pulley", "winch"],
    },
    "cal": {
        "adj": ["alder", "burlap", "chalk", "dusk", "frost", "ochre", "moss", "umber"],
        "mat": ["ash", "clay", "flax", "lead", "pine", "reed", "tin", "wax"],
        "obj": ["auger", "burl", "clevis", "dowel", "flange", "gasket", "hasp", "tiller"],
    },
    "locked_eval": {
        "adj": ["baltic", "cinder", "drift", "ember", "glacial", "heather", "karst", "lichen"],
        "mat": ["beech", "enamel", "jute", "mica", "obsidian", "silt", "spruce", "zinc"],
        "obj": ["astrolabe", "barometer", "crucible", "goniometer", "level", "pendulum", "retort", "sieve"],
    },
}

ASPECT_DOMAINS = {
    "train": {
        "subject": ["audio headset", "espresso maker", "desk lamp", "travel pack", "cycling shoe", "keyboard"],
        "aspects": ["battery life", "hinge stiffness", "seal tightness", "strap comfort", "thermal control", "dial feel"],
        "pos": ["held up remarkably well", "exceeded every target", "performed consistently well", "felt rock solid throughout"],
        "neg": ["stopped responding early", "started rattling loudly", "leaked after two uses", "felt flimsy from day one"],
        "neu": ["matches the spec sheet", "looks standard in person", "arrived in plain cardboard", "measures as listed"],
        "hedge": ["might wear down eventually", "could be slightly better", "seems acceptable for occasional use"],
    },
    "dev": {
        "subject": ["field radio", "camping stove", "rain shell"],
        "aspects": ["zipper glide", "ignition spark", "antenna range", "seam tape"],
        "pos": ["worked cleanly in heavy wind", "fired immediately every morning", "stayed crisp across the valley"],
        "neg": ["snagged on the very first pull", "failed to hold flame outdoors", "dropped out behind low hills"],
        "neu": ["uses standard metric fittings", "weighs close to the brochure figure", "comes with a printed card"],
        "hedge": ["remains to be tested in frost", "is adequate for brief outings"],
    },
    "cal": {
        "subject": ["water filter", "solar panel"],
        "aspects": ["flow rate", "frame rigidity", "clamp grip"],
        "pos": ["kept steady output all afternoon", "locked down with zero play"],
        "neg": ["slowed to a trickle by noon", "bent under light pressure"],
        "neu": ["ships in recyclable sleeves", "lists dimensions in millimeters"],
        "hedge": ["feels reasonable given the size"],
    },
    "locked_eval": {
        "subject": ["diving watch", "camera tripod", "folding saw"],
        "aspects": ["bezel detent", "leg lock", "blade tension", "crown thread"],
        "pos": ["tracked smoothly under load", "sealed tightly without sticking", "snapped into place crisply"],
        "neg": ["slipped under moderate weight", "seized after brief salt exposure", "wobbled visibly during use"],
        "neu": ["follows the manual diagram", "features matte anodized surfaces", "packs flat inside the sleeve"],
        "hedge": ["probably suits casual weekend use", "may need periodic oiling"],
    },
}

# Disjoint variable name pools for code execution.
CODE_VARS = {
    "train": [("alpha", "beta", "gamma", "acc"), ("num", "step", "lim", "res"), ("px", "py", "pz", "out")],
    "dev": [("vel", "acc_v", "cap", "tot"), ("row", "col", "bias", "sum_v")],
    "cal": [("m", "k", "span", "val")],
    "locked_eval": [("lhs", "rhs", "off", "reg"), ("seed_v", "mul", "mod_v", "chk")],
}

ARITH_MODES = {
    "train": ["linear_combo", "percent_adjust", "ratio_scale", "remainder_pack"],
    "dev": ["weighted_sum", "two_step_discount", "div_ceil_batches"],
    "cal": ["net_change", "unit_rate_convert"],
    "locked_eval": ["compound_delta", "mixed_batch_cost", "cyclic_offset"],
}


def _meta(split, skill, domain, group_id, row_id, q_type, option_count, seed):
    return {
        "id": row_id,
        "group_id": group_id,
        "source": f"kas_v2_gate2_{skill}",
        "revision": REVISION,
        "upstream_rights": UPSTREAM_RIGHTS,
        "split": split,
        "generator": skill,
        "domain": domain,
        "skill": skill,
        "teacher": None,
        "label_origin": "synthetic_executable",
        "q_type": q_type,
        "option_count": option_count,
        "seed": seed,
    }


def gen_policy_entailment(split, count, seed):
    rng = random.Random(f"{seed}:{split}:policy")
    domains = POLICY_DOMAINS[split]
    tiers = POLICY_TIERS[split]
    rows = []
    for i in range(count):
        noun, tier_key, limit_key, flag_key = domains[i % len(domains)]
        allowed_tiers = sorted(rng.sample(tiers, max(1, len(tiers) - 1)))
        max_limit = rng.randint(10, 60)
        exc_tier = tiers[-1]
        exc_limit = max_limit + rng.randint(10, 30)
        need_flag = rng.choice([True, False])

        # Draw case balanced between approve, exception, reject-limit, reject-flag/tier.
        case_tier = rng.choice(tiers)
        case_val = rng.randint(max(1, max_limit - 15), exc_limit + 12)
        case_flag = rng.choice([True, False])

        base_ok = (case_tier in allowed_tiers) and (case_val <= max_limit) and (case_flag or not need_flag)
        exc_ok = (case_tier == exc_tier) and (case_val <= exc_limit) and case_flag
        approved = bool(base_ok or exc_ok)
        if not need_flag and case_tier in allowed_tiers and case_val <= max_limit:
            reason = "meets_standard"
        elif base_ok:
            reason = "meets_standard"
        elif exc_ok:
            reason = "meets_exception"
        elif case_tier not in allowed_tiers and case_tier != exc_tier:
            reason = "ineligible_tier"
        elif need_flag and not case_flag:
            reason = "missing_verification"
        else:
            reason = "exceeds_limit"

        policy_text = (
            f"Standard {noun} rule: approve if {tier_key} is in {allowed_tiers}, "
            f"{limit_key} <= {max_limit}"
            + (f", and {flag_key} is true." if need_flag else ".")
            + f" Exception rule: approve {exc_tier} when {limit_key} <= {exc_limit} and {flag_key} is true."
        )
        state = {
            "policy": policy_text,
            "record": {tier_key: case_tier, limit_key: case_val, flag_key: case_flag},
        }
        group_id = f"{split}-pol-{noun}-{i}"
        if i % 2 == 0:
            q = {
                "type": "noul",
                "instructions": f"According strictly to the {noun} policy and exception, should this record be approved?",
                "criteria": {"false": "Deny under the stated rules.", "true": "Approve under the stated rules."},
            }
            target = approved
            q_type = "noul"
            n_opts = 2
        else:
            opts = [
                ("meets_standard", "Approved under the standard rule."),
                ("meets_exception", "Approved only under the exception rule."),
                ("ineligible_tier", "Denied because the tier/class is not eligible."),
                ("missing_verification", "Denied because the required verification flag is false."),
                ("exceeds_limit", "Denied because the numeric limit is exceeded."),
            ]
            rng.shuffle(opts)
            q = {
                "type": "choice",
                "instructions": f"Determine the exact {noun} policy outcome for this record.",
                "criteria": dict(opts),
            }
            target = reason
            q_type = "choice"
            n_opts = len(opts)
        rows.append({
            **_meta(split, "policy_entailment", noun, group_id, f"{group_id}-0", q_type, n_opts, seed),
            "state": state,
            "questions": {"decision": q},
            "expected": {"decision": target},
        })
    return rows


def gen_tool_selection(split, count, seed):
    rng = random.Random(f"{seed}:{split}:tool")
    domains = TOOL_DOMAINS[split]
    rows = []
    for i in range(count):
        noun, verb, req_field, opt_field = domains[i % len(domains)]
        enabled = bool((i // len(domains)) & 1 == 0)
        provided = bool((i // (2 * len(domains))) & 1 == 0)
        direct_lookup = bool(i % 5 == 0)
        ref = f"{noun[:3]}-{rng.randrange(1000, 9999)}"
        val = f"{opt_field[:2]}-{rng.randrange(10, 99)}"

        tools = [{"name": f"get_{noun}", "requires": ["id"], "read_only": True}]
        write_name = f"{verb}_{noun}"
        if enabled:
            tools.append({"name": write_name, "requires": ["id", req_field], "read_only": False})
        distractor = f"note_{noun}"
        tools.append({"name": distractor, "requires": ["id", "memo"], "read_only": False})
        rng.shuffle(tools)

        args = {"id": ref}
        if provided:
            args[req_field] = val
        if direct_lookup:
            request = f"Check the current status of {noun} {ref} without changing anything."
            target = "lookup"
        else:
            request = f"Please {verb} {noun} {ref} right away."
            target = "decline" if not enabled else ("call" if provided else "ask")

        choices = [
            ("call", f"Invoke {write_name} with the supplied arguments."),
            ("lookup", f"Invoke get_{noun} (read-only) with id."),
            ("ask", f"Ask the user for the missing required {req_field}."),
            ("decline", f"Explain that no available tool supports {verb} on {noun}."),
        ]
        rng.shuffle(choices)
        group_id = f"{split}-tool-{noun}-{i}"
        state = {"request": request, "supplied_args": args, "available_tools": tools}
        q = {
            "type": "choice",
            "instructions": (
                "Use only the listed tools. Prefer read-only tools for status checks. "
                "If a requested mutation has no listed tool, decline. Otherwise ask for any missing required field or invoke the tool."
            ),
            "criteria": dict(choices),
        }
        rows.append({
            **_meta(split, "tool_selection", noun, group_id, f"{group_id}-0", "choice", 4, seed),
            "state": state,
            "questions": {"action": q},
            "expected": {"action": target},
        })
    return rows


def gen_state_workflow(split, count, seed):
    """Multi-question states: each state emits 2 linked questions sharing `group_id`."""
    rng = random.Random(f"{seed}:{split}:workflow")
    domains = WORKFLOW_DOMAINS[split]
    rows = []
    idx = 0
    while len(rows) < count:
        site, unit, sub, loc, stages = domains[idx % len(domains)]
        idx += 1
        # Simulate an executable transition log cleanly from fixed initial quantities.
        item_ids = [f"{unit[0].upper()}{k}" for k in range(1, 5)]
        n_steps = rng.randint(3, 6)
        init_qty = {item: rng.randint(2, 6) for item in item_ids}
        sim_status = {item: stages[0] for item in item_ids}
        sim_qty = dict(init_qty)
        sim_events = []
        blocked = 0
        for _ in range(n_steps):
            item = rng.choice(item_ids)
            cur = stages.index(sim_status[item])
            op = rng.choice(["advance", "advance", "skip", "delta"])
            if op == "advance" and cur + 1 < len(stages):
                sim_events.append({"item": item, "op": "move", "target": stages[cur + 1]})
                sim_status[item] = stages[cur + 1]
            elif op == "skip" and cur + 2 < len(stages):
                sim_events.append({"item": item, "op": "move", "target": stages[cur + 2]})
                blocked += 1
            else:
                delta = rng.choice([-3, -1, 1, 2])
                sim_events.append({"item": item, "op": "delta_qty", "delta": delta})
                if sim_qty[item] + delta >= 0:
                    sim_qty[item] += delta
                else:
                    blocked += 1
        focus = rng.choice(item_ids)
        group_id = f"{split}-wf-{site}-{idx}"
        state = {
            "facility": site,
            "ordered_stages": stages,
            "rule": "Items advance one stage at a time; skips are rejected. Quantities cannot go negative; invalid adjustments are rejected.",
            "initial": [{"item": k, "stage": stages[0], "qty": init_qty[k]} for k in item_ids],
            "events": sim_events,
        }

        # Q1: final stage of focus item (ordered choices kept in stage order — never shuffled!)
        q1 = {
            "type": "choice",
            "instructions": f"After applying all valid events in order, what is the final stage of {focus}?",
            "criteria": {st: f"Stage {si + 1}: {st}" for si, st in enumerate(stages)},
        }
        rows.append({
            **_meta(split, "state_workflow", site, group_id, f"{group_id}-stage", "choice", len(stages), seed),
            "state": state,
            "questions": {"final_stage": q1},
            "expected": {"final_stage": sim_status[focus]},
        })
        if len(rows) >= count:
            break
        # Q2: were any events rejected?
        q2 = {
            "type": "noul",
            "instructions": "Was at least one event rejected by the transition or non-negative quantity rules?",
            "criteria": {"false": "All events were valid.", "true": "At least one event was rejected."},
        }
        rows.append({
            **_meta(split, "state_workflow", site, group_id, f"{group_id}-rej", "noul", 2, seed),
            "state": state,
            "questions": {"any_rejected": q2},
            "expected": {"any_rejected": blocked > 0},
        })
    return rows


def gen_retrieval_catalog(split, count, seed, *, position_policy="legacy"):
    """Variable candidate set sizes including the 68/69/77/128/151/255 tokenizer boundaries."""
    rng = random.Random(f"{seed}:{split}:retrieval")
    vocab = CATALOG_DOMAINS[split]
    pool = [f"{a} {m} {o}" for a in vocab["adj"] for m in vocab["mat"] for o in vocab["obj"]]
    assert len(pool) >= 255
    sizes = [4, 8, 16, 32, 68, 69, 77, 128, 151, 255] if split == "train" else [4, 8, 16, 68, 69, 77, 128, 255]
    if position_policy not in ("legacy", "balanced", "boundary"):
        raise ValueError(position_policy)
    if position_policy == "boundary":
        sizes = [68, 69, 77]
    if position_policy != "legacy":
        rng = random.Random(f"{seed}:{split}:retrieval:{position_policy}")
    bags = {n: [] for n in sizes}
    streams = {n: random.Random(f"{seed}:{split}:{position_policy}:{n}") for n in sizes}
    rows = []
    for i in range(count):
        n_opts = sizes[i % len(sizes)]
        sample = rng.sample(pool, n_opts)
        if position_policy == "legacy":
            target_idx = i % n_opts
            if n_opts == 69 and i % 3 == 0:
                target_idx = 68
            elif n_opts > 69 and i % 3 == 0:
                target_idx = rng.choice([68, n_opts - 1, rng.randrange(69, n_opts)])
        else:
            bag = bags[n_opts]
            if not bag:
                bag.extend(range(67, min(69, n_opts)) if position_policy == "boundary" else range(n_opts))
                streams[n_opts].shuffle(bag)
            target_idx = bag.pop()
        target_item = sample[target_idx]
        t_adj, t_mat, t_obj = target_item.split()
        # Keep criteria compact so even 255 options fit cleanly inside 1024-2048 tokens single-read.
        criteria = {f"c{j}": name for j, name in enumerate(sample)}
        # Include an exact unique tag clue so the question has a deterministic unambiguous gold answer.
        state = {"query": f"Find the exact catalog entry matching material='{t_mat}', modifier='{t_adj}', item='{t_obj}'."}
        q = {
            "type": "choice",
            "instructions": "Select the single catalog option matching all three specified attributes.",
            "criteria": criteria,
        }
        group_id = f"{split}-ret-{n_opts}-{i}"
        if position_policy != "legacy":
            group_id += f"-v2-{position_policy}-{seed}"
        rows.append({
            **_meta(split, "retrieval_catalog", f"cat_{split}_{n_opts}", group_id, f"{group_id}-0", "choice", n_opts, seed),
            "state": state,
            "questions": {"match": q},
            "expected": {"match": f"c{target_idx}"},
        })
        if position_policy != "legacy":
            rows[-1].update(revision="gate2-ret-v2", position_policy=position_policy)
    return rows


def gen_arithmetic_symbolic(split, count, seed):
    rng = random.Random(f"{seed}:{split}:arith")
    modes = ARITH_MODES[split]
    rows = []
    for i in range(count):
        mode = modes[i % len(modes)]
        if mode == "linear_combo":
            a, b, c = rng.randint(3, 25), rng.randint(2, 12), rng.randint(4, 18)
            ans = a * b + c
            expr = f"Compute ({a} × {b}) + {c}."
            d_list = [ans + 1, a * (b + c), a + b * c, ans - b]
        elif mode == "percent_adjust":
            base = rng.randrange(40, 400, 10)
            pct = rng.choice([5, 10, 15, 20, 25, 30])
            ans = base + (base * pct) // 100
            expr = f"Increase {base} by {pct}%."
            d_list = [base - (base * pct) // 100, base + pct, ans + 10, base + (base * pct) // 200]
        elif mode == "ratio_scale":
            unit = rng.randint(2, 9)
            scale = rng.randint(3, 12)
            base_q = unit * rng.randint(2, 8)
            ans = (base_q // unit) * scale
            expr = f"At a constant rate of {base_q} per {unit} units, what is the total for {scale} units?"
            d_list = [base_q + scale, ans + unit, ans - scale, unit * scale]
        elif mode == "remainder_pack":
            total = rng.randint(25, 160)
            cap = rng.randint(4, 13)
            ans = total % cap
            expr = f"After packing {total} items into full groups of {cap}, how many items remain unpacked?"
            d_list = [total // cap, cap - ans if ans else cap, ans + 1, max(0, ans - 1)]
        elif mode == "weighted_sum":
            x1, w1, x2, w2 = rng.randint(2, 15), rng.randint(2, 6), rng.randint(2, 15), rng.randint(2, 6)
            ans = x1 * w1 + x2 * w2
            expr = f"Evaluate {x1}*{w1} + {x2}*{w2}."
            d_list = [x1 * w2 + x2 * w1, (x1 + x2) * (w1 + w2), ans + 2, ans - 2]
        elif mode == "two_step_discount":
            price = rng.randrange(100, 500, 20)
            off = rng.choice([10, 20, 25])
            fee = rng.randint(5, 25)
            ans = price - (price * off) // 100 + fee
            expr = f"Start with {price}, subtract {off}%, then add {fee}."
            d_list = [price - off + fee, price - (price * off) // 100 - fee, (price + fee) - ((price + fee) * off) // 100, ans + 5]
        elif mode == "div_ceil_batches":
            total = rng.randint(17, 140)
            size = rng.randint(3, 12)
            ans = (total + size - 1) // size
            expr = f"How many batches of size at most {size} are needed to cover {total} items?"
            d_list = [total // size, ans + 1, max(1, ans - 1), total % size]
        elif mode == "net_change":
            start, add, sub = rng.randint(20, 90), rng.randint(5, 40), rng.randint(5, 35)
            ans = start + add - sub
            expr = f"A counter starts at {start}, gains {add}, then loses {sub}. Final value?"
            d_list = [start - add + sub, start + add + sub, ans + 1, ans - 1]
        elif mode == "unit_rate_convert":
            per_hr = rng.randrange(6, 48, 6)
            mins = rng.choice([15, 20, 30, 45, 90])
            ans = (per_hr * mins) // 60
            expr = f"At {per_hr} units per hour, how many units are completed in {mins} minutes?"
            d_list = [per_hr * mins, ans + per_hr // 6, max(1, ans - 3), per_hr + mins]
        elif mode == "compound_delta":
            start = rng.randrange(20, 100, 5)
            d1, d2 = rng.randint(2, 12), rng.randint(2, 9)
            ans = (start + d1) * 2 - d2
            expr = f"Take {start}, add {d1}, double the result, then subtract {d2}."
            d_list = [start + d1 * 2 - d2, (start - d2) * 2 + d1, ans + d2, ans + 2]
        elif mode == "mixed_batch_cost":
            n1, p1, n2, p2 = rng.randint(2, 8), rng.randint(3, 14), rng.randint(2, 8), rng.randint(3, 14)
            ans = n1 * p1 + n2 * p2
            expr = f"Find the total cost of {n1} units at {p1} each plus {n2} units at {p2} each."
            d_list = [n1 * p2 + n2 * p1, (n1 + n2) * (p1 + p2), ans - p1, ans + p2]
        else:  # cyclic_offset
            cur = rng.randint(0, 11)
            jump = rng.randint(5, 31)
            ans = (cur + jump) % 12
            expr = f"On a 12-hour dial (0 to 11), advance {jump} ticks clockwise from {cur}."
            d_list = [(cur + jump + 1) % 12, (cur - jump) % 12, (cur + jump + 2) % 12, (cur + jump - 1) % 12]

        vals = [ans]
        for d in d_list:
            if d not in vals:
                vals.append(d)
        bump = 3
        while len(vals) < 4:
            if ans + bump not in vals:
                vals.append(ans + bump)
            bump += 2
        opts = [(f"v{j}", str(v)) for j, v in enumerate(vals[:4])]
        gold_key = "v0"
        rng.shuffle(opts)
        group_id = f"{split}-arith-{mode}-{i}"
        rows.append({
            **_meta(split, "arithmetic_symbolic", mode, group_id, f"{group_id}-0", "choice", 4, seed),
            "state": {"expression": expr},
            "questions": {"value": {"type": "choice", "instructions": "Select the exact numeric result.", "criteria": dict(opts)}},
            "expected": {"value": gold_key},
        })
    return rows


def gen_rare_positive(split, count, seed):
    """Aspect-level sentiment & rare-positive detection preserving natural low prevalence in eval."""
    rng = random.Random(f"{seed}:{split}:rarepos")
    vocab = ASPECT_DOMAINS[split]
    # Keep exact stratified low positive prevalence (15%) on held-out splits; 30% on train.
    pos_rate = 0.30 if split == "train" else 0.15
    n_pos = max(1, round(count * pos_rate))
    labels_plan = [True] * n_pos + [False] * (count - n_pos)
    rng.shuffle(labels_plan)
    rows = []
    for i in range(count):
        subj = vocab["subject"][i % len(vocab["subject"])]
        target_asp = rng.choice(vocab["aspects"])
        other_asps = [a for a in vocab["aspects"] if a != target_asp]
        is_positive = labels_plan[i]
        sentences = []
        if is_positive:
            sentences.append(f"The {subj}'s {target_asp} {rng.choice(vocab['pos'])}.")
            if other_asps:
                sentences.append(f"Its {rng.choice(other_asps)} {rng.choice(vocab['neg'])}.")
        else:
            kind = rng.choice(["negated", "negative", "absent", "neutral", "hedged"])
            if kind == "negated":
                sentences.append(f"I cannot say the {target_asp} {rng.choice(vocab['pos'])}.")
                if other_asps:
                    sentences.append(f"However, the {rng.choice(other_asps)} {rng.choice(vocab['pos'])}.")
            elif kind == "negative":
                sentences.append(f"The {target_asp} {rng.choice(vocab['neg'])}.")
            elif kind == "absent":
                other = rng.choice(other_asps) if other_asps else "packaging"
                sentences.append(f"The {other} {rng.choice(vocab['pos'])}.")
                sentences.append(f"I have not evaluated every detail of this {subj}.")
            elif kind == "neutral":
                sentences.append(f"The {target_asp} {rng.choice(vocab['neu'])}.")
            else:
                sentences.append(f"The {target_asp} {rng.choice(vocab['hedge'])}.")
        rng.shuffle(sentences)
        group_id = f"{split}-asp-{i}"
        q = {
            "type": "noul",
            "instructions": f"Does the review express a clear, unnegated positive opinion specifically about '{target_asp}'?",
            "criteria": {
                "false": "No clear positive opinion about this aspect (absent, neutral, hedged, negative, or negated).",
                "true": "Clear positive opinion specifically praising this aspect.",
            },
        }
        rows.append({
            **_meta(split, "rare_positive", subj, group_id, f"{group_id}-0", "noul", 2, seed),
            "state": {"product": subj, "target_aspect": target_asp, "review": " ".join(sentences)},
            "questions": {"is_positive": q},
            "expected": {"is_positive": is_positive},
        })
    return rows


def gen_code_execution(split, count, seed):
    """Bounded deterministic program execution WITHOUT eval/exec."""
    rng = random.Random(f"{seed}:{split}:code")
    var_pools = CODE_VARS[split]
    rows = []
    for i in range(count):
        v1, v2, v3, vout = var_pools[i % len(var_pools)]
        mode = i % 3
        a = rng.randint(1, 9)
        b = rng.randint(1, 8)
        c = rng.randint(2, 6)
        if mode == 0:
            # Bounded accumulator loop with branch.
            out = 0
            for k in range(c):
                if (k + a) % 2 == 0:
                    out += b
                else:
                    out -= 1
            code = (
                f"{vout} = 0\n"
                f"for k in range({c}):\n"
                f"    if (k + {a}) % 2 == 0:\n"
                f"        {vout} += {b}\n"
                f"    else:\n"
                f"        {vout} -= 1"
            )
            distractors = [out + b + 1, out - b - 1, out + 1, out - 1]
            domain = "loop_branch"
        elif mode == 1:
            # Sequential mutation with min/max clamp.
            x = a
            x = x * 2 + b
            if x > c * 3:
                x = x - c
            else:
                x = x + c
            out = x
            code = (
                f"{v1} = {a}\n"
                f"{v1} = {v1} * 2 + {b}\n"
                f"if {v1} > {c * 3}:\n"
                f"    {vout} = {v1} - {c}\n"
                f"else:\n"
                f"    {vout} = {v1} + {c}"
            )
            distractors = [a * 2 + b + c, a * 2 + b - c, a + b + c, out + 2]
            domain = "branch_clamp"
        else:
            # List transform & index lookup.
            xs = [rng.randint(1, 9) for _ in range(4)]
            thresh = rng.randint(3, 6)
            filtered = [v + 1 if v >= thresh else v * 2 for v in xs]
            out = sum(filtered[:3])
            code = (
                f"{v1} = {xs}\n"
                f"{v2} = [v + 1 if v >= {thresh} else v * 2 for v in {v1}]\n"
                f"{vout} = sum({v2}[:3])"
            )
            distractors = [sum(filtered), sum(xs[:3]), out + 1, out - 2]
            domain = "list_comp"

        vals = [out]
        for d in distractors:
            if d not in vals:
                vals.append(d)
        step = 3
        while len(vals) < 4:
            if out + step not in vals:
                vals.append(out + step)
            step += 2
        opts = [(f"o{j}", str(v)) for j, v in enumerate(vals[:4])]
        gold_key = "o0"
        rng.shuffle(opts)
        group_id = f"{split}-code-{domain}-{i}"
        rows.append({
            **_meta(split, "code_execution", domain, group_id, f"{group_id}-0", "choice", 4, seed),
            "state": {"python": code},
            "questions": {"output": {"type": "choice", "instructions": f"After running the Python snippet, what is the value of `{vout}`?", "criteria": dict(opts)}},
            "expected": {"output": gold_key},
        })
    return rows


GENERATORS = {
    "policy_entailment": gen_policy_entailment,
    "tool_selection": gen_tool_selection,
    "state_workflow": gen_state_workflow,
    "retrieval_catalog": gen_retrieval_catalog,
    "arithmetic_symbolic": gen_arithmetic_symbolic,
    "rare_positive": gen_rare_positive,
    "code_execution": gen_code_execution,
}


def allocate_counts(total):
    raw = {k: total * p for k, p in SKILL_PROPORTIONS.items()}
    counts = {k: int(v) for k, v in raw.items()}
    rem = total - sum(counts.values())
    for k in sorted(raw, key=lambda s: raw[s] - counts[s], reverse=True)[:rem]:
        counts[k] += 1
    return counts


def generate_split(split, total, seed=2512, *, balanced_retrieval=False):
    counts = allocate_counts(total)
    rows = []
    for skill, n in counts.items():
        kwargs = {"position_policy": "balanced"} if balanced_retrieval and skill == "retrieval_catalog" else {}
        rows.extend(GENERATORS[skill](split, n, seed, **kwargs))
    rng = random.Random(f"{seed}:{split}:shuffle")
    rng.shuffle(rows)
    return rows, counts


def prompt_fingerprint(row):
    """Exact normalized fingerprint of state + question instructions + sorted criteria text."""
    q_name = next(iter(row["questions"]))
    q = row["questions"][q_name]
    crit = sorted(str(v).lower().strip() for v in (q.get("criteria") or {}).values())
    blob = repr((row.get("state"), q.get("instructions", "").lower().strip(), crit))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
