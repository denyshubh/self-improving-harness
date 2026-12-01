"""Domain models for settlement reconciliation. All amounts are integers in minor units (FR-3)."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StringConstraints, model_validator


class Category(StrEnum):
    FEE_NETTING = "fee_netting"
    TIMING_CUTOFF = "timing_cutoff"
    SPLIT_DEPOSIT = "split_deposit"
    REFUND_NETTING = "refund_netting"
    CHARGEBACK = "chargeback"
    FX_CONVERSION = "fx_conversion"
    DUPLICATE = "duplicate"
    UNEXPLAINED = "unexplained_variance"


class Comparison(StrEnum):
    LEDGER_TO_SETTLEMENT = "ledger_vs_settlement"
    SETTLEMENT_TO_BANK = "settlement_vs_bank"


RecordId = Annotated[str, StringConstraints(pattern=r"^(LED|STL|BNK)-\d{6}$")]
Currency = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=600, strip_whitespace=True)]


class MatchedRecords(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ledger: list[RecordId] = Field(default_factory=list, max_length=200)
    settlement: list[RecordId] = Field(default_factory=list, max_length=50)
    bank: list[RecordId] = Field(default_factory=list, max_length=50)

    def all_ids(self) -> list[str]:
        return [*self.ledger, *self.settlement, *self.bank]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: ShortText = Field(description="Name of the tool whose result supports this resolution.")
    reference: ShortText = Field(description="Record ID or query the result came from.")
    note: ShortText = Field(description="What the result shows.")


class Resolution(BaseModel):
    """The single structured answer for one exception (FR-2).

    ``categories == ["unexplained_variance"]`` is an escalation: no records are matched
    and no adjustment is proposed.
    """

    model_config = ConfigDict(extra="forbid")

    categories: list[Category] = Field(
        min_length=1,
        max_length=2,
        description="Exception type. One entry, or two when two types combine in one case.",
    )
    matched: MatchedRecords = Field(default_factory=MatchedRecords)
    adjustment_minor: StrictInt = Field(
        description="Part of the variance explained by a computed amount (fees, FX), in minor units. 0 otherwise."
    )
    currency: Currency
    evidence: list[Evidence] = Field(min_length=1, max_length=20)
    confidence: Literal["high", "medium", "low"]
    rationale: ShortText

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be unique")
        if Category.UNEXPLAINED in self.categories:
            if len(self.categories) != 1:
                raise ValueError("unexplained_variance cannot be combined with another category")
            if self.matched.all_ids() or self.adjustment_minor != 0:
                raise ValueError("an escalation must not match records or propose an adjustment")
        return self

    @property
    def is_escalation(self) -> bool:
        return self.categories == [Category.UNEXPLAINED]


class GroundTruth(BaseModel):
    """Label for one case. Lives only in the verifier's private storage."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    categories: tuple[Category, ...]
    ledger: tuple[str, ...] = ()
    settlement: tuple[str, ...] = ()
    bank: tuple[str, ...] = ()
    adjustment_minor: int = 0
    currency: str
    decoy: str | None = None

    @property
    def escalate(self) -> bool:
        return self.categories == (Category.UNEXPLAINED,)
