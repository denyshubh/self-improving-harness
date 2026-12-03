"""Seeded synthetic data generator (F17, FR-33, NFR-5).

Builds merchants, ledgers, settlement batches and bank lines, injects labelled
exceptions by rule, and writes two separate SQLite files: the public data store and
the verifier's private labels. Generation is fully determined by the seed.

Only synthetic values are produced. No card numbers are generated at all, and every
identifier is short enough that no 13-19 digit run (a possible PAN) can appear.
"""

import hashlib
import json
import random
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from recon_taskpack import rules
from recon_taskpack.models import Category, Comparison, GroundTruth
from recon_taskpack.store import DATA_FILENAME, LABELS_FILENAME, LABELS_SCHEMA, SCHEMA

GENERATOR_VERSION = 2
SPLIT_SIZES = {"dev": 60, "validation": 40, "test_id": 100, "test_ood": 60}
BASE_DATE = date(2026, 3, 2)
CASES_PER_MERCHANT = 5
WINDOW = (-1, 0, 1, 2)

L2S, S2B = Comparison.LEDGER_TO_SETTLEMENT.value, Comparison.SETTLEMENT_TO_BANK.value
SINGLE_KINDS = (
    "fee_netting", "timing_cutoff", "split_multi_batch", "refund_netting",
    "chargeback", "fx_conversion", "duplicate", "split_multi_deposit",
)  # fmt: skip
DECOY_KINDS = ("decoy_fee", "decoy_timing", "decoy_chargeback", "decoy_fx", "decoy_plain")
COMPOUND_KINDS = (
    ("fee_netting", "timing_cutoff"),
    ("refund_netting", "duplicate"),
    ("timing_cutoff", "duplicate"),
    ("split_multi_deposit", "chargeback"),
)
KIND_CATEGORY = {
    "fee_netting": Category.FEE_NETTING,
    "timing_cutoff": Category.TIMING_CUTOFF,
    "split_multi_batch": Category.SPLIT_DEPOSIT,
    "split_multi_deposit": Category.SPLIT_DEPOSIT,
    "refund_netting": Category.REFUND_NETTING,
    "chargeback": Category.CHARGEBACK,
    "fx_conversion": Category.FX_CONVERSION,
    "duplicate": Category.DUPLICATE,
}
S2B_KINDS = {"split_multi_batch", "split_multi_deposit", "chargeback", "fx_conversion", "decoy_chargeback", "decoy_fx"}
FX_BASE_RATES = {"EUR": 1.0840, "GBP": 1.2710, "CAD": 0.7320, "AUD": 0.6610}
MCCS = ("5411", "5812", "5999", "5732", "7011", "5651", "5941", "4121")


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 20261130
    split_sizes: dict[str, int] = field(default_factory=lambda: dict(SPLIT_SIZES))
    escalate_share: float = 0.10
    # Heavy days need more sequential lookups than a short turn limit allows; light days do not.
    captures_per_day: tuple[int, int] = (65, 100)
    bank_noise_per_day: tuple[int, int] = (60, 90)
    light_share: float = 0.10
    light_captures_per_day: tuple[int, int] = (10, 25)
    light_bank_noise_per_day: tuple[int, int] = (3, 8)
    high_volume_captures: tuple[int, int] = (100, 125)
    context_captures: tuple[int, int] = (3, 6)


@dataclass(frozen=True)
class _CaseSpec:
    split: str
    kinds: tuple[str, ...]
    flavour: str  # standard | multi_currency | high_volume


class _Retry(Exception):
    """The drawn case was ambiguous; draw it again."""


@dataclass
class _Day:
    day: str
    batch_id: str
    ledger: list[dict[str, Any]] = field(default_factory=list)
    lines: list[tuple[str, int]] = field(default_factory=list)
    fee_delta: int = 0
    fee: int = 0
    funding: list[dict[str, Any]] | None = None

    @property
    def gross(self) -> int:
        return sum(amount for _, amount in self.lines)

    @property
    def net(self) -> int:
        return self.gross - self.fee


class _World:
    def __init__(self) -> None:
        self.rows: dict[str, list[tuple[Any, ...]]] = {
            name: []
            for name in (
                "merchants", "fee_plans", "fx_rates", "ledger", "settlement_batches",
                "settlement_lines", "bank_lines", "cases",
            )
        }  # fmt: skip
        self.labels: list[GroundTruth] = []
        self.counters: dict[str, int] = {}
        self.fx: dict[tuple[str, str, str], tuple[str, int]] = {}
        self.pools: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    def next_id(self, prefix: str) -> str:
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        width = 4 if prefix in ("MER", "CASE") else 6
        return f"{prefix}-{self.counters[prefix]:0{width}d}"


def _plan_split(split: str, size: int, config: GeneratorConfig, rng: random.Random) -> list[_CaseSpec]:
    n_escalate = round(size * config.escalate_share)
    specs: list[_CaseSpec] = []
    if split == "test_ood":
        flavours = ("multi_currency", "high_volume")
        for i in range(n_escalate):
            kind = ("decoy_fee", "decoy_timing", "decoy_chargeback", "decoy_plain")[i % 4]
            specs.append(_CaseSpec(split, (kind,), flavours[i % 2]))
        singles = [k for k in SINGLE_KINDS if k != "fx_conversion"]
        for i in range(size - n_escalate):
            bucket = i % 3
            if bucket == 0:
                specs.append(_CaseSpec(split, (singles[(i // 3) % len(singles)],), "multi_currency"))
            elif bucket == 1:
                specs.append(_CaseSpec(split, COMPOUND_KINDS[(i // 3) % len(COMPOUND_KINDS)], "standard"))
            else:
                specs.append(_CaseSpec(split, (SINGLE_KINDS[(i // 3) % len(SINGLE_KINDS)],), "high_volume"))
    else:
        for i in range(n_escalate):
            specs.append(_CaseSpec(split, (DECOY_KINDS[i % len(DECOY_KINDS)],), "standard"))
        for i in range(size - n_escalate):
            specs.append(_CaseSpec(split, (SINGLE_KINDS[i % len(SINGLE_KINDS)],), "standard"))
    rng.shuffle(specs)
    return specs


def _merchant_type(kinds: tuple[str, ...]) -> str:
    if "fx_conversion" in kinds or "decoy_fx" in kinds:
        return "fx"
    if "fee_netting" in kinds or "decoy_fee" in kinds:
        return "net"
    return "gross"


def _merchant_for(world: _World, rng: random.Random, spec: _CaseSpec) -> dict[str, Any]:
    kind = _merchant_type(spec.kinds)
    volume = "high" if spec.flavour == "high_volume" else "standard"
    key = (spec.split, kind, spec.flavour)
    pool = world.pools.setdefault(key, [])
    if not pool or pool[-1]["cases"] >= CASES_PER_MERCHANT:
        merchant_id = world.next_id("MER")
        plan_id = f"PLAN-{world.counters['MER']:04d}"
        world.rows["fee_plans"].append((plan_id, rng.choice((145, 160, 175, 190, 210, 245)), rng.choice((8, 10, 12, 15, 20))))
        if kind == "fx":
            currencies, funding = [rng.choice(sorted(FX_BASE_RATES))], "USD"
        elif spec.flavour == "multi_currency":
            currencies, funding = rng.sample(["USD", "EUR", "GBP", "CAD"], rng.choice((2, 3))), "SAME"
        else:
            currencies, funding = [rng.choice(("USD", "EUR", "GBP"))], "SAME"
        merchant = {
            "merchant_id": merchant_id,
            "currencies": currencies,
            "funding": funding,
            "plan_id": plan_id,
            "plan": world.rows["fee_plans"][-1],
            "net": kind == "net",
            "cutoff": rng.choice(("20:00", "21:00", "22:00")),
            "lag": rng.choice((1, 2)),
            "base": BASE_DATE + timedelta(days=rng.randrange(0, 7)),
            "cases": 0,
        }
        world.rows["merchants"].append(
            (
                merchant_id, rng.choice(MCCS), json.dumps(currencies), funding, plan_id,
                "net" if kind == "net" else "gross_monthly", merchant["cutoff"], merchant["lag"], volume,
            )
        )  # fmt: skip
        pool.append(merchant)
    return pool[-1]


def _timestamp(day: str, seconds: int) -> str:
    return f"{day}T{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}Z"


def _cutoff_seconds(merchant: dict[str, Any]) -> int:
    hours, minutes = merchant["cutoff"].split(":")
    return int(hours) * 3600 + int(minutes) * 60


def _capture(world: _World, rng: random.Random, merchant: dict[str, Any], day: str, currency: str, late: bool = False):
    cutoff = _cutoff_seconds(merchant)
    seconds = rng.randrange(cutoff + 300, 23 * 3600 + 55 * 60) if late else rng.randrange(6 * 3600, cutoff - 1200)
    return {
        "ledger_id": world.next_id("LED"),
        "merchant_id": merchant["merchant_id"],
        "business_date": day,
        "posted_at": _timestamp(day, seconds),
        "entry_type": "capture",
        "amount_minor": rng.randrange(500, 48_000),
        "currency": currency,
        "auth_ref": f"AUTH-{rng.getrandbits(32):08X}",
    }


def _fx_rate(world: _World, rng: random.Random, day: str, base: str) -> tuple[str, int]:
    key = (day, base, "USD")
    if key not in world.fx:
        rate = FX_BASE_RATES[base] * (1 + rng.uniform(-0.01, 0.01))
        world.fx[key] = (f"{rate:.6f}", 30)
        world.rows["fx_rates"].append((*key, *world.fx[key]))
    return world.fx[key]


def _new_days(world, rng, merchant, case_day: date, currency: str, counts: dict[int, int]) -> dict[int, _Day]:
    days: dict[int, _Day] = {}
    for offset in WINDOW:
        day = (case_day + timedelta(days=offset)).isoformat()
        entry = _Day(day=day, batch_id=world.next_id("STL"))
        entry.ledger = [_capture(world, rng, merchant, day, currency) for _ in range(counts[offset])]
        entry.lines = [(row["ledger_id"], row["amount_minor"]) for row in entry.ledger]
        days[offset] = entry
    return days


def _write_days(world: _World, rng, merchant, days: dict[int, _Day], currency: str, funding_currency: str) -> None:
    for entry in days.values():
        world.rows["ledger"] += [tuple(row.values()) for row in entry.ledger]
        world.rows["settlement_batches"].append(
            (
                entry.batch_id, merchant["merchant_id"], entry.day, currency, entry.gross, entry.fee,
                entry.net, len(entry.lines), funding_currency,
            )
        )  # fmt: skip
        world.rows["settlement_lines"] += [
            (entry.batch_id, number, ledger_id, amount) for number, (ledger_id, amount) in enumerate(entry.lines, 1)
        ]
        for line in entry.funding or []:
            world.rows["bank_lines"].append(
                (
                    line["bank_line_id"], merchant["merchant_id"], line["value_date"], line["amount_minor"],
                    funding_currency, line["line_type"], line["reference"],
                )
            )  # fmt: skip


def _deposit(world: _World, merchant, value_date: str, amount: int, line_type: str = "deposit", reference: str = ""):
    return {
        "bank_line_id": world.next_id("BNK"),
        "value_date": value_date,
        "amount_minor": amount,
        "line_type": line_type,
        "reference": reference or f"ACQ SETTLEMENT {merchant['merchant_id']}",
    }


def _build_case(world: _World, rng: random.Random, config: GeneratorConfig, spec: _CaseSpec) -> None:
    merchant = _merchant_for(world, rng, spec)
    case_day = merchant["base"] + timedelta(days=10 * merchant["cases"])
    merchant["cases"] += 1
    day_iso = case_day.isoformat()
    currency = merchant["currencies"][0] if len(merchant["currencies"]) == 1 else rng.choice(merchant["currencies"])
    is_fx = merchant["funding"] == "USD" and currency != "USD"
    funding_currency = "USD" if is_fx else currency
    kinds = spec.kinds
    comparison = S2B if kinds[0] in S2B_KINDS or (kinds[0] == "decoy_plain" and rng.random() < 0.5) else L2S
    light = spec.flavour != "high_volume" and rng.random() < config.light_share
    noise_range = config.light_bank_noise_per_day if light else config.bank_noise_per_day
    if spec.flavour == "high_volume":
        low, high = config.high_volume_captures
    else:
        low, high = config.light_captures_per_day if light else config.captures_per_day
    counts = {offset: rng.randint(*config.context_captures) for offset in WINDOW}
    counts[0] = rng.randint(low, high)
    days = _new_days(world, rng, merchant, case_day, currency, counts)
    today = days[0]
    value_date = rules.add_days(day_iso, merchant["lag"])

    truth_ledger: list[str] = []
    truth_settlement: list[str] = []
    truth_bank: list[str] = []
    adjustment = 0
    historical: list[dict[str, Any]] = []
    on_time = list(today.ledger)

    # Phase 1: ledger and settlement content.
    for kind in kinds:
        if kind in ("timing_cutoff", "decoy_timing"):
            late = [
                _capture(world, rng, merchant, day_iso, currency, late=True)
                for _ in range(1 if kind == "decoy_timing" else rng.choice((1, 1, 2, 3)))
            ]
            today.ledger += late
            if kind == "timing_cutoff":
                target = days[rng.choice((1, 2))]
                target.lines += [(row["ledger_id"], row["amount_minor"]) for row in late]
                truth_ledger += [row["ledger_id"] for row in late]
                truth_settlement.append(target.batch_id)
        elif kind == "refund_netting":
            for original in rng.sample(on_time, rng.choice((1, 2, 3))):
                refund = {
                    **original,
                    "ledger_id": world.next_id("LED"),
                    "posted_at": _timestamp(day_iso, rng.randrange(6 * 3600, _cutoff_seconds(merchant) - 600)),
                    "entry_type": rng.choice(("refund", "reversal")),
                    "amount_minor": -rng.randrange(max(100, original["amount_minor"] // 4), original["amount_minor"] + 1),
                }
                today.ledger.append(refund)
                today.lines.append((refund["ledger_id"], refund["amount_minor"]))
                truth_ledger.append(refund["ledger_id"])
            truth_settlement.append(today.batch_id)
        elif kind == "duplicate":
            for original in rng.sample(on_time, rng.choice((1, 1, 2))):
                seconds = int(original["posted_at"][11:13]) * 3600 + int(original["posted_at"][14:16]) * 60
                copy = {**original, "ledger_id": world.next_id("LED"), "posted_at": _timestamp(day_iso, seconds + rng.randrange(61, 119))}
                today.ledger.append(copy)
                truth_ledger.append(copy["ledger_id"])
        elif kind == "decoy_plain" and comparison == L2S:
            index = rng.randrange(len(today.lines))
            ledger_id, amount = today.lines[index]
            today.lines[index] = (ledger_id, amount - rng.randrange(40, min(400, amount - 50)))
        elif kind == "decoy_fee":
            today.fee_delta = rng.choice((-1, 1)) * rng.randrange(35, 300)
        elif kind in ("chargeback", "decoy_chargeback"):
            back = 10 * rng.randrange(2, 6) + rng.randrange(4, 8)
            original = _capture(world, rng, merchant, rules.add_days(day_iso, -back), currency)
            historical.append(original)

    # Phase 2: fees. Net-settled merchants have fees deducted in every batch.
    if merchant["net"]:
        _, percent_bps, fixed_fee = merchant["plan"]
        for entry in days.values():
            entry.fee = rules.schedule_fee([amount for _, amount in entry.lines], percent_bps, fixed_fee) + entry.fee_delta
        if "fee_netting" in kinds:
            adjustment -= today.fee
            truth_settlement.append(today.batch_id)

    # Phase 3: funding.
    rate, tolerance_bps = ("1", 0)
    for _offset, entry in days.items():
        amount = entry.net
        if is_fx:
            day_rate, _ = _fx_rate(world, rng, entry.day, currency)
            amount = rules.fx_expected(entry.net, day_rate) + rng.randrange(-3, 4)
        entry.funding = [_deposit(world, merchant, rules.add_days(entry.day, merchant["lag"]), amount)]
    if is_fx:
        rate, tolerance_bps = _fx_rate(world, rng, day_iso, currency)
    expected_funding = rules.fx_expected(today.net, rate) if is_fx else today.net
    assert today.funding is not None
    for kind in kinds:
        if kind in ("fx_conversion", "decoy_fx"):
            tolerance = rules.fx_tolerance(expected_funding, tolerance_bps)
            if tolerance < 4:
                raise _Retry
            if kind == "fx_conversion":
                delta = rng.choice((-1, 1)) * rng.randrange(max(1, tolerance // 4), tolerance + 1)
            else:
                delta = rng.choice((-1, 1)) * rng.randrange(2 * tolerance + 1, 6 * tolerance + 2)
            today.funding[0]["amount_minor"] = expected_funding + delta
            if kind == "fx_conversion":
                adjustment += delta
                truth_settlement.append(today.batch_id)
                truth_bank.append(today.funding[0]["bank_line_id"])
        elif kind == "split_multi_batch":
            previous = days[-1]
            previous.funding = []
            today.funding[0]["amount_minor"] = today.net + previous.net
            truth_settlement += [previous.batch_id, today.batch_id]
            truth_bank.append(today.funding[0]["bank_line_id"])
        elif kind == "split_multi_deposit":
            parts = rng.choice((2, 2, 3))
            cuts = sorted(rng.sample(range(today.net // 10, today.net - today.net // 10), parts - 1))
            amounts = [b - a for a, b in zip([0, *cuts], [*cuts, today.net], strict=True)]
            today.funding[0]["amount_minor"] = amounts[0]
            for extra_index, amount in enumerate(amounts[1:], 1):
                later = rules.add_days(value_date, extra_index if rng.random() < 0.5 else 1)
                today.funding.append(_deposit(world, merchant, later, amount))
            truth_settlement.append(today.batch_id)
            truth_bank += [line["bank_line_id"] for line in today.funding]
        elif kind in ("chargeback", "decoy_chargeback"):
            original = historical[-1]
            amount = original["amount_minor"]
            if kind == "decoy_chargeback":
                amount += rng.choice((-1, 1)) * rng.randrange(25, 400)
            debit = _deposit(world, merchant, value_date, -amount, "chargeback_debit", f"CHARGEBACK {original['ledger_id']}")
            today.funding.append(debit)
            if kind == "chargeback":
                truth_bank.append(debit["bank_line_id"])
                truth_ledger.append(original["ledger_id"])
        elif kind == "decoy_plain" and comparison == S2B:
            today.funding[0]["amount_minor"] -= rng.randrange(40, 900)

    all_funding = [line for entry in days.values() for line in entry.funding or []]
    if comparison == L2S:
        expected = sum(row["amount_minor"] for row in today.ledger if row["entry_type"] == "capture")
        actual = today.net
    else:
        expected = expected_funding
        actual = sum(line["amount_minor"] for line in all_funding if line["value_date"] == value_date)
    variance = actual - expected
    escalate = any(kind.startswith("decoy_") for kind in kinds)
    if variance == 0:
        raise _Retry

    if "split_multi_deposit" in kinds:
        later = {
            line["bank_line_id"]: line["amount_minor"]
            for line in all_funding
            if value_date < line["value_date"] <= rules.add_days(value_date, 3) and line["line_type"] == "deposit"
        }
        shortfall = today.net - today.funding[0]["amount_minor"]
        if len(rules.subsets_summing_to(later, shortfall)) != 1:
            raise _Retry

    if not escalate:
        by_id = {row["ledger_id"]: row for entry in days.values() for row in entry.ledger}
        by_id.update({row["ledger_id"]: row for row in historical})
        batches = {e.batch_id: {"batch_date": e.day, "net_minor": e.net} for e in days.values()}
        bank = {line["bank_line_id"]: line for line in all_funding}
        explained = rules.explained_amount(
            comparison=comparison,
            business_date=day_iso,
            value_date=value_date,
            ledger=[by_id[i] for i in truth_ledger],
            settlement=[batches[i] for i in dict.fromkeys(truth_settlement)],
            bank=[bank[i] for i in truth_bank],
            adjustment_minor=adjustment,
        )
        if explained != variance:
            raise AssertionError(f"generator bug: {kinds} explains {explained}, variance is {variance}")

    # Unrelated activity on the same bank account. IDs are then reassigned in shuffled
    # order so neither position on a page nor ID order reveals which lines are deposits.
    noise_lines: list[dict[str, Any]] = []
    for entry in days.values():
        for _ in range(rng.randint(*noise_range)):
            credit = rng.random() < 0.6
            line = _deposit(
                world, merchant, rules.add_days(entry.day, merchant["lag"]), rng.randrange(1_000, 900_000) * (1 if credit else -1),
                "other_credit" if credit else "other_debit", f"{'WIRE IN' if credit else 'ACH OUT'} {rng.getrandbits(24):06X}",
            )  # fmt: skip
            noise_lines.append(line)
    every_line = [*all_funding, *noise_lines]
    new_ids = sorted(line["bank_line_id"] for line in every_line)
    rng.shuffle(every_line)
    remap = {line["bank_line_id"]: new_id for line, new_id in zip(every_line, new_ids, strict=True)}
    for line in every_line:
        line["bank_line_id"] = remap[line["bank_line_id"]]
    truth_bank = [remap[line_id] for line_id in truth_bank]
    for entry in days.values():
        rng.shuffle(entry.lines)

    world.rows["ledger"] += [tuple(row.values()) for row in historical]
    _write_days(world, rng, merchant, days, currency, funding_currency)
    world.rows["bank_lines"] += [
        (
            line["bank_line_id"],
            merchant["merchant_id"],
            line["value_date"],
            line["amount_minor"],
            funding_currency,
            line["line_type"],
            line["reference"],
        )
        for line in noise_lines
    ]
    for other in merchant["currencies"]:
        if other != currency:  # unrelated activity in the merchant's other currencies
            noise = _new_days(world, rng, merchant, case_day, other, {o: rng.randint(2, 5) for o in WINDOW})
            for entry in noise.values():
                entry.funding = [_deposit(world, merchant, rules.add_days(entry.day, merchant["lag"]), entry.net)]
            _write_days(world, rng, merchant, noise, other, other)

    case_id = world.next_id("CASE")
    case_currency = funding_currency if comparison == S2B else currency
    world.rows["cases"].append(
        (case_id, spec.split, merchant["merchant_id"], day_iso, comparison, case_currency, expected, actual, variance)
    )
    categories = (Category.UNEXPLAINED,) if escalate else tuple(sorted({KIND_CATEGORY[k] for k in kinds}))
    world.labels.append(
        GroundTruth(
            case_id=case_id,
            categories=categories,
            ledger=() if escalate else tuple(sorted(truth_ledger)),
            settlement=() if escalate else tuple(sorted(set(truth_settlement))),
            bank=() if escalate else tuple(sorted(truth_bank)),
            adjustment_minor=0 if escalate else adjustment,
            currency=case_currency,
            decoy=kinds[0] if escalate else None,
        )
    )


def split_hash(case_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(case_ids)).encode()).hexdigest()


def _snapshot(world: _World) -> tuple[dict[str, int], dict[str, list[tuple[Any, ...]]], int, dict[Any, Any], dict[Any, Any]]:
    return (
        dict(world.counters),
        {name: list(rows) for name, rows in world.rows.items()},
        len(world.labels),
        dict(world.fx),
        {key: [dict(m) for m in pool] for key, pool in world.pools.items()},
    )


def _restore(world: _World, snapshot) -> None:
    world.counters, world.rows, n_labels, world.fx, world.pools = snapshot
    del world.labels[n_labels:]


def build_world(config: GeneratorConfig) -> _World:
    world = _World()
    for split, size in config.split_sizes.items():
        plan_rng = random.Random(f"{config.seed}:{split}:plan")  # noqa: S311 - seeded data generation
        for index, spec in enumerate(_plan_split(split, size, config, plan_rng)):
            for attempt in range(50):
                snapshot = _snapshot(world)
                try:
                    rng = random.Random(f"{config.seed}:{split}:{index}:{attempt}")  # noqa: S311 - seeded data generation
                    _build_case(world, rng, config, spec)
                    break
                except _Retry:
                    _restore(world, snapshot)
            else:
                raise RuntimeError(f"could not generate an unambiguous case for {spec}")
    return world


def generate_dataset(data_dir: Path, labels_dir: Path, config: GeneratorConfig | None = None) -> dict[str, Any]:
    """Write the public data store and the private labels; returns the dataset manifest."""
    config = config or GeneratorConfig()
    data_path, labels_path = Path(data_dir) / DATA_FILENAME, Path(labels_dir) / LABELS_FILENAME
    if data_path.exists() or labels_path.exists():
        raise FileExistsError("dataset already exists; remove it explicitly to regenerate")
    world = build_world(config)
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    Path(labels_dir).mkdir(parents=True, exist_ok=True, mode=0o700)

    digest = hashlib.sha256()
    for name in sorted(world.rows):
        digest.update(json.dumps([name, sorted(world.rows[name], key=repr)], sort_keys=True, default=str).encode())
    split_ids: dict[str, list[str]] = {}
    for row in world.rows["cases"]:
        split_ids.setdefault(row[1], []).append(row[0])
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": config.seed,
        "dataset_hash": digest.hexdigest(),
        "split_sizes": {split: len(ids) for split, ids in split_ids.items()},
        "split_hashes": {split: split_hash(ids) for split, ids in split_ids.items()},
    }

    with sqlite3.connect(data_path) as connection:
        connection.executescript(SCHEMA)
        for name, rows in world.rows.items():
            if rows:
                marks = ",".join("?" * len(rows[0]))
                connection.executemany(f"INSERT INTO {name} VALUES ({marks})", rows)  # noqa: S608 - fixed table names
        connection.executemany("INSERT INTO manifest VALUES (?, ?)", [(key, json.dumps(value)) for key, value in manifest.items()])
    with sqlite3.connect(labels_path) as connection:
        connection.executescript(LABELS_SCHEMA)
        connection.executemany(
            "INSERT INTO labels VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    t.case_id, json.dumps([c.value for c in t.categories]), json.dumps(t.ledger),
                    json.dumps(t.settlement), json.dumps(t.bank), t.adjustment_minor, t.currency, t.decoy,
                )
                for t in world.labels
            ],
        )  # fmt: skip
    labels_path.chmod(0o600)
    return manifest
