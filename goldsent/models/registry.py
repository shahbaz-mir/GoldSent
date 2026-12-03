"""Benchmark models (Table III) and the ablation study (Section V-A)."""
from __future__ import annotations

from dataclasses import dataclass

from goldsent.features.build import GROUPS, INDIA_GROUPS

PRICE = ["price_mcx", "price_xau"]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    arch: str               # naive_prev | naive_majority | tree | lstm | lstm_attention | goldsent
    groups: tuple[str, ...]
    question: str = ""
    requires: tuple[str, ...] = ()   # skip the model if any of these groups is missing

    def runnable(self, present: dict) -> bool:
        return all(g in present for g in self.requires)

    def available(self, present: dict) -> "ModelSpec":
        """Drop groups that are missing from the feature table."""
        return ModelSpec(self.name, self.arch, tuple(g for g in self.groups if g in present),
                         self.question, self.requires)


ALL = tuple(GROUPS)
_NON_MCX_MARKET = {"price_xau", "cross_market"}
_NON_XAU_MARKET = {"price_mcx", "cross_market", *INDIA_GROUPS}

BENCHMARKS: list[ModelSpec] = [
    ModelSpec("naive_prev", "naive_prev", ("price_mcx", "price_xau"), "Lower bound"),
    ModelSpec("naive_majority", "naive_majority", ("price_mcx",), "Lower bound"),
    ModelSpec("price_only", "lstm", tuple(PRICE), "RQ1, RQ2"),
    ModelSpec("price_macro", "lstm", (*PRICE, "macro"), "RQ2", ("macro",)),
    ModelSpec("price_macro_news", "lstm", (*PRICE, "macro", "news"), "RQ2", ("news",)),
    ModelSpec("price_macro_social", "lstm", (*PRICE, "macro", "social"), "RQ2", ("social",)),
    ModelSpec("price_macro_cot", "lstm", (*PRICE, "macro", "positioning"), "RQ2", ("positioning",)),
    ModelSpec("single_market_mcx", "lstm_attention", tuple(g for g in ALL if g not in _NON_MCX_MARKET), "RQ1"),
    ModelSpec("single_market_xau", "lstm_attention", tuple(g for g in ALL if g not in _NON_XAU_MARKET), "RQ1"),
    ModelSpec("full_no_attention", "lstm", ALL, "RQ3"),
    ModelSpec("full_tree", "tree", ALL, "RQ3"),
    ModelSpec("goldsent", "goldsent", ALL, "All"),
]

# Pre-registered test (docs/preregistration.md): does the newly added data lower the
# Brier loss of the same model trained without it? Each pair is (with new data, without).
NEW_GROUPS = ("demand", "social")
_BASE = tuple(g for g in ALL if g not in NEW_GROUPS)
PREREG_SPECS: list[ModelSpec] = [
    ModelSpec("goldsent_base", "goldsent", _BASE, "Pre-registered: without new data"),
    ModelSpec("full_tree_base", "tree", _BASE, "Pre-registered: without new data"),
]
PREREG_PAIRS = [("goldsent", "goldsent_base"), ("full_tree", "full_tree_base")]
PREREG_MODELS = ["naive_majority", "price_only", "goldsent", "goldsent_base", "full_tree", "full_tree_base"]

ABLATION_REMOVALS = {
    "cross_market": ["price_xau", "cross_market"] ,
    "news": ["news"],
    "social": ["social"],
    "cot": ["positioning"],
    "india_specific": INDIA_GROUPS,
}


def ablation_specs() -> list[ModelSpec]:
    """Remove one input group at a time from the full model, then the attention layer."""
    specs = [ModelSpec(f"ablate_{name}", "goldsent", tuple(g for g in ALL if g not in drop), "Ablation",
                       requires=tuple(drop))  # removing a group that is absent would just repeat goldsent
             for name, drop in ABLATION_REMOVALS.items()]
    specs.append(ModelSpec("ablate_attention", "lstm", ALL, "Ablation"))
    return specs


def get_specs(names: list[str] | None = None, ablation: bool = False) -> list[ModelSpec]:
    specs = list(BENCHMARKS) + (ablation_specs() if ablation else [])
    if names:
        by_name = {s.name: s for s in BENCHMARKS + PREREG_SPECS + ablation_specs()}
        unknown = set(names) - set(by_name)
        if unknown:
            raise KeyError(f"Unknown models: {sorted(unknown)}. Known: {sorted(by_name)}")
        specs = [by_name[n] for n in names] + ([s for s in ablation_specs() if s.name not in names] if ablation else [])
    return specs
