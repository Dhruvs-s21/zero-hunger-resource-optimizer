"""
╔══════════════════════════════════════════════════════════════════╗
║        Zero Hunger Resource Optimizer  (Robust Edition)         ║
║        SDG 2 — Smart Allocation Engine                          ║
╚══════════════════════════════════════════════════════════════════╝

Pipeline:
  1. SchemaDetector   — auto-maps any CSV columns to standard fields
  2. DataCleaner      — cleans, validates, synthesizes missing data
  3. ValidationReport — warns loudly about every assumption made
  4. InventoryRanker  — Merge Sort by Priority Index
  5. GreedyAllocator  — satisfies Community Center calorie targets

Usage:
    # Basic (auto-detect everything)
    python zero_hunger_optimizer.py --input food.csv

    # With a custom column-mapping override file
    python zero_hunger_optimizer.py --input food.csv --mapping my_mapping.json

    # Generate a blank mapping template for your sheet
    python zero_hunger_optimizer.py --input food.csv --gen_mapping

    # Specify output directory
    python zero_hunger_optimizer.py --input food.csv --output_dir results/
"""

import pandas as pd
import numpy as np
import argparse
import os
import sys
import json
import zipfile
import difflib
import warnings
import threading
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Optional
import matplotlib
matplotlib.use("Agg")   # save to file without needing a display
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════

COMMUNITY_CENTERS = {
    "CC-Alpha":   200_000,
    "CC-Beta":    300_000,
    "CC-Gamma":   155_000,
    "CC-Delta":   255_000,
    "CC-Epsilon": 183_000,
}

SATURATION_THRESHOLD = 0.95
RANDOM_SEED          = 42
PERISHABLE_MAX_HOURS = 72

# Fuzzy match confidence threshold (0-1). Below this -> warn + skip.
FUZZY_THRESHOLD = 0.6

# Standard field names the rest of the pipeline always expects.
STANDARD_FIELDS = [
    "product_name",
    "protein_g",
    "calories",
    "total_weight_g",
    "hours_to_expiry",
    "category_id",
    "publication_date",
]

# Known aliases for each standard field (used for fuzzy matching)
FIELD_ALIASES = {
    "product_name":    ["product_name", "name", "description", "food_name",
                        "item_name", "food_description", "item", "product",
                        "food_item", "commodity", "title"],
    "protein_g":       ["protein_g", "protein", "proteins", "prot",
                        "protein_per_100g", "protein_content", "proteine"],
    "calories":        ["calories", "calorie", "kcal", "energy_kcal",
                        "energy", "cal", "calories_per_100g",
                        "caloric_value", "energy_value"],
    "total_weight_g":  ["total_weight_g", "weight", "weight_g", "total_weight",
                        "quantity_g", "quantity", "mass_g", "mass",
                        "net_weight", "amount_g", "grams"],
    "hours_to_expiry": ["hours_to_expiry", "shelf_life", "shelf_life_hours",
                        "expiry_hours", "hours_remaining", "time_to_expiry",
                        "ttl_hours", "expires_in", "shelf_life_h"],
    "category_id":     ["category_id", "food_category_id", "category",
                        "cat_id", "food_group", "group_id", "group",
                        "food_type", "type_id"],
    "publication_date":["publication_date", "date", "pub_date", "added_date",
                        "date_added", "entry_date", "created_date"],
}

# ── Real-Time Monitor settings ────────────────────────────────────
# Each "tick" simulates 1 hour passing in the real world.
# TICK_INTERVAL_SECONDS : how many real seconds = 1 simulated hour
# MONITOR_HOURS         : how many simulated hours to run (0 = infinite)
TICK_INTERVAL_SECONDS = 1    # 1 real second = 1 simulated hour
MONITOR_HOURS         = 0    # 0 = run until Ctrl+C
DISPOSAL_THRESHOLD_HOURS = 0 # items at exactly 0 hrs go to disposal
# ──────────────────────────────────────────────────────────────────

PERISHABLE_KEYWORDS = [
    "milk", "yogurt", "yoghurt", "cheese", "cream", "egg", "meat", "beef",
    "pork", "chicken", "poultry", "lamb", "fish", "seafood", "shrimp",
    "salmon", "tuna", "spinach", "lettuce", "salad", "fresh", "tofu",
    "bread", "dough", "juice", "sausage", "butter", "curd", "paneer"
]
STABLE_KEYWORDS = [
    "canned", "dried", "powder", "flour", "rice", "pasta", "bean",
    "lentil", "nut", "seed", "oil", "vinegar", "sugar", "salt",
    "cracker", "biscuit", "cereal", "oat", "pickle", "jam", "honey",
    "chocolate", "coffee", "tea", "spice", "seasoning", "sauce"
]


# ══════════════════════════════════════════════════════════════════
# DATA CLASSES
# ══════════════════════════════════════════════════════════════════

@dataclass
class FieldMapping:
    standard_field: str
    source_column:  Optional[str]
    confidence:     float
    method:         str   # "exact", "fuzzy", "manual", "not_found"


@dataclass
class ValidationWarning:
    level:   str   # "INFO", "WARN", "ERROR"
    field:   str
    message: str


# ══════════════════════════════════════════════════════════════════
# CLASS: SchemaDetector
# ══════════════════════════════════════════════════════════════════

class SchemaDetector:
    """
    Auto-detects which columns in the source CSV correspond to each
    standard field using exact match, then fuzzy match via difflib,
    then falls back to manual overrides from a JSON mapping file.
    Emits a detailed warning for every assumption it makes.
    """

    def __init__(self, source_columns: list, manual_mapping: dict = None):
        self.source_columns = [c.strip() for c in source_columns]
        self.manual_mapping = manual_mapping or {}
        self.mappings       = []
        self.warnings       = []
        self._used_cols     = set()

    def _exact_match(self, aliases: list) -> Optional[str]:
        lower_cols = {c.lower(): c for c in self.source_columns}
        for alias in aliases:
            col = lower_cols.get(alias.lower())
            if col and col not in self._used_cols:
                return col
        return None

    def _fuzzy_match(self, aliases: list) -> tuple:
        best_col, best_score = None, 0.0
        for alias in aliases:
            for col in self.source_columns:
                if col in self._used_cols:
                    continue
                score = difflib.SequenceMatcher(None, alias.lower(), col.lower()).ratio()
                if score > best_score:
                    best_score, best_col = score, col
        if best_score >= FUZZY_THRESHOLD:
            return best_col, best_score
        return None, best_score

    def detect(self) -> "SchemaDetector":
        self.mappings   = []
        self._used_cols = set()

        for field in STANDARD_FIELDS:
            aliases = FIELD_ALIASES[field]

            # 1. Manual override
            if field in self.manual_mapping:
                col = self.manual_mapping[field]
                if col in self.source_columns:
                    self.mappings.append(FieldMapping(field, col, 1.0, "manual"))
                    self._used_cols.add(col)
                    self.warnings.append(ValidationWarning(
                        "INFO", field, f"Manually mapped -> '{col}'"
                    ))
                    continue
                else:
                    self.warnings.append(ValidationWarning(
                        "WARN", field,
                        f"Manual mapping '{col}' not found in columns. Falling back to auto-detect."
                    ))

            # 2. Exact match
            col = self._exact_match(aliases)
            if col:
                self.mappings.append(FieldMapping(field, col, 1.0, "exact"))
                self._used_cols.add(col)
                self.warnings.append(ValidationWarning(
                    "INFO", field, f"Exact match -> '{col}'"
                ))
                continue

            # 3. Fuzzy match
            col, score = self._fuzzy_match(aliases)
            if col:
                self.mappings.append(FieldMapping(field, col, round(score, 2), "fuzzy"))
                self._used_cols.add(col)
                self.warnings.append(ValidationWarning(
                    "WARN", field,
                    f"Fuzzy match -> '{col}' (confidence: {score:.0%}). "
                    f"If wrong, use --mapping to override."
                ))
                continue

            # 4. Not found
            self.mappings.append(FieldMapping(field, None, 0.0, "not_found"))
            is_required = field == "product_name"
            level = "ERROR" if is_required else "WARN"
            self.warnings.append(ValidationWarning(
                level, field,
                "NOT FOUND in sheet. Will halt." if is_required
                else "NOT FOUND. Will be SYNTHESIZED with random values — accuracy not guaranteed."
            ))

        return self

    def get_mapping_dict(self) -> dict:
        return {m.standard_field: m.source_column for m in self.mappings}

    def has_errors(self) -> bool:
        return any(m.method == "not_found" and m.standard_field == "product_name"
                   for m in self.mappings)

    def print_report(self):
        print("\n" + "=" * 62)
        print("  SCHEMA DETECTION REPORT")
        print("=" * 62)
        icons = {"INFO": "[OK]  ", "WARN": "[WARN]", "ERROR": "[ERR] "}
        for w in self.warnings:
            print(f"  {icons[w.level]} [{w.field:20s}] {w.message}")
        print("=" * 62)

    def generate_mapping_template(self, source_columns: list) -> dict:
        return {
            "_instructions": (
                "Fill in the right-hand side with your sheet's column name. "
                "Set to null if the field does not exist in your sheet."
            ),
            **{field: None for field in STANDARD_FIELDS},
            "_available_columns": source_columns,
        }


# ══════════════════════════════════════════════════════════════════
# CLASS: DataCleaner
# ══════════════════════════════════════════════════════════════════

class DataCleaner:
    """
    Applies the detected schema mapping, cleans each field,
    and synthesizes values only when genuinely missing.
    Tracks every cell it synthesized for the validation report.
    """

    def __init__(self, df: pd.DataFrame, mapping: dict):
        self.raw     = df
        self.mapping = mapping
        self.cleaned = None
        self.synthesis_counts = {}
        self._rng = np.random.default_rng(RANDOM_SEED)

    def _read_col(self, field: str) -> Optional[pd.Series]:
        col = self.mapping.get(field)
        if col and col in self.raw.columns:
            return self.raw[col].copy()
        return None

    def _synth_count(self, field: str, mask: pd.Series):
        self.synthesis_counts[field] = int(mask.sum())

    def _clean_product_name(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self._read_col("product_name")
        if s is not None:
            cleaned = s.astype(str).str.strip().str.title()
            cleaned = cleaned.replace("Nan", "Unknown Item").replace("None", "Unknown Item")
            df["product_name"] = cleaned
            self._synth_count("product_name", s.isna())
        else:
            df["product_name"] = "Unknown Item"
            self._synth_count("product_name", pd.Series([True] * len(df)))
        return df

    def _clean_numeric(self, df: pd.DataFrame, field: str,
                       lo: float, hi: float, decimals: int = 2) -> pd.DataFrame:
        s = self._read_col(field)
        if s is not None:
            num = pd.to_numeric(s, errors="coerce")
            bad = num.isna() | (num <= 0)
            self._synth_count(field, bad)
            if bad.any():
                num[bad] = np.round(self._rng.uniform(lo, hi, bad.sum()), decimals)
            df[field] = num
        else:
            df[field] = np.round(self._rng.uniform(lo, hi, len(df)), decimals)
            self._synth_count(field, pd.Series([True] * len(df)))
        return df

    def _keyword_shelf_life(self, names: pd.Series) -> list:
        # Use self._rng (NOT a new fixed-seed RNG) so values are spread
        # across the full range and include small numbers that will actually
        # expire during a monitor run.
        hours = []
        for name in names.fillna("").str.lower():
            is_p = any(kw in name for kw in PERISHABLE_KEYWORDS)
            is_s = any(kw in name for kw in STABLE_KEYWORDS)
            if is_p and not is_s:
                h = int(self._rng.integers(1, PERISHABLE_MAX_HOURS))
            elif is_s and not is_p:
                h = int(self._rng.integers(PERISHABLE_MAX_HOURS + 1, 720))
            else:
                h = int(self._rng.integers(1, 720))
            hours.append(h)
        return hours

    def _clean_shelf_life(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self._read_col("hours_to_expiry")
        if s is not None:
            num = pd.to_numeric(s, errors="coerce")
            bad = num.isna()
            self._synth_count("hours_to_expiry", bad)
            if bad.any():
                synth = self._keyword_shelf_life(df["product_name"][bad])
                num[bad] = synth
            df["hours_to_expiry"] = num.astype(int)
        else:
            df["hours_to_expiry"] = self._keyword_shelf_life(df["product_name"])
            self._synth_count("hours_to_expiry", pd.Series([True] * len(df)))
        return df

    def _assign_perishability(self, df: pd.DataFrame) -> pd.DataFrame:
        df["perishability_category"] = np.where(
            df["hours_to_expiry"] <= PERISHABLE_MAX_HOURS, "perishable", "stable"
        )
        return df

    def _clean_category(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self._read_col("category_id")
        df["category_id"] = pd.to_numeric(s, errors="coerce") if s is not None else np.nan
        return df

    def _clean_date(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self._read_col("publication_date")
        if s is not None:
            df["publication_date"] = (
                pd.to_datetime(s, errors="coerce")
                  .dt.strftime("%Y-%m-%d")
                  .fillna(datetime.today().strftime("%Y-%m-%d"))
            )
        else:
            df["publication_date"] = datetime.today().strftime("%Y-%m-%d")
        return df

    def _assign_item_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.reset_index(drop=True)
        df.insert(0, "item_id", [f"F{str(i+1).zfill(4)}" for i in range(len(df))])
        return df

    def _drop_invalid(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df[(df["protein_g"] > 0) & (df["calories"] > 0) & (df["total_weight_g"] > 0)]
        dropped = before - len(df)
        if dropped:
            print(f"  [WARN] Dropped {dropped} rows with non-positive nutrition values.")
        return df

    def clean(self) -> "DataCleaner":
        df = self.raw.copy()
        df = self._clean_product_name(df)
        df = self._clean_numeric(df, "protein_g",      0.1, 35.0)
        df = self._clean_numeric(df, "calories",       20,  450.0, decimals=1)
        df = self._clean_numeric(df, "total_weight_g", 100, 3000.0, decimals=1)
        df = self._clean_shelf_life(df)
        df = self._assign_perishability(df)
        df = self._clean_category(df)
        df = self._clean_date(df)
        df = self._drop_invalid(df)
        df = self._assign_item_ids(df)

        self.cleaned = df[[
            "item_id", "product_name", "category_id", "publication_date",
            "protein_g", "calories", "total_weight_g",
            "hours_to_expiry", "perishability_category"
        ]]
        return self

    def get(self) -> pd.DataFrame:
        return self.cleaned

    def print_synthesis_report(self):
        total = len(self.cleaned) if self.cleaned is not None else 1
        print("\n  SYNTHESIS REPORT")
        print("  (synthesized = randomly generated, NOT read from source)")
        print("  " + "-" * 56)
        any_synth = False
        for field, count in self.synthesis_counts.items():
            if count == 0:
                continue
            any_synth = True
            pct = count / total * 100
            tag = "[ALL]    " if count == total else "[PARTIAL]"
            print(f"  {tag} {field:20s} -> {count:,} / {total:,} rows ({pct:.1f}%) synthesized")
        if not any_synth:
            print("  [OK] No synthesis needed — all fields read from source.")
        print()


# ══════════════════════════════════════════════════════════════════
# CLASS: InventoryRanker  (Merge Sort)
# ══════════════════════════════════════════════════════════════════

class InventoryRanker:
    """
    priority_index = (protein_g x calories) / hours_to_expiry
    Sorted DESC via Merge Sort.
    Tie-breaker: protein-to-calorie density DESC.
    Data Triage: hours_to_expiry <= 0  ->  disposal log.
    """

    def __init__(self, df: pd.DataFrame):
        self.df       = df.copy()
        self.ranked   = None
        self.disposed = None

    def _compute_priority(self, df: pd.DataFrame) -> pd.DataFrame:
        df["priority_index"] = np.round(
            (df["protein_g"] * df["calories"]) / df["hours_to_expiry"], 4
        )
        return df

    def _triage(self, df: pd.DataFrame):
        expired = df[df["hours_to_expiry"] <= 0].copy()
        expired["disposal_reason"] = "expired_or_zero_shelf_life"
        valid   = df[df["hours_to_expiry"] > 0].copy()
        print(f"  Data Triage: {len(expired)} items expired/invalid -> disposal log.")
        return valid, expired

    def _sort_key(self, r: dict) -> tuple:
        density = r["protein_g"] / max(r["calories"], 1)
        return (r["priority_index"], density)

    def _merge_sort(self, records: list) -> list:
        if len(records) <= 1:
            return records
        mid   = len(records) // 2
        left  = self._merge_sort(records[:mid])
        right = self._merge_sort(records[mid:])
        return self._merge(left, right)

    def _merge(self, left: list, right: list) -> list:
        result, i, j = [], 0, 0
        while i < len(left) and j < len(right):
            if self._sort_key(left[i]) >= self._sort_key(right[j]):
                result.append(left[i]); i += 1
            else:
                result.append(right[j]); j += 1
        result.extend(left[i:])
        result.extend(right[j:])
        return result

    def rank(self) -> "InventoryRanker":
        df = self._compute_priority(self.df)
        valid, expired = self._triage(df)
        self.disposed  = expired
        self.ranked    = pd.DataFrame(
            self._merge_sort(valid.to_dict("records"))
        ).reset_index(drop=True)
        print(f"  Ranked {len(self.ranked):,} valid items.")
        return self

    def get_ranked(self)   -> pd.DataFrame: return self.ranked
    def get_disposed(self) -> pd.DataFrame: return self.disposed


# ══════════════════════════════════════════════════════════════════
# CLASS: GreedyAllocator
# ══════════════════════════════════════════════════════════════════

class GreedyAllocator:
    """
    Greedy allocation:
    - Iterates ranked inventory for each center.
    - At 95% saturation: attempts partial allocation to avoid overshoot.
    - Each item allocated to at most one center.
    """

    def __init__(self, ranked: pd.DataFrame, centers: dict):
        self.ranked    = ranked
        self.centers   = centers
        self.plan      = []
        self.used_ids  = set()

    def _calories(self, row: dict, weight: float) -> float:
        return round((row["calories"] / 100.0) * weight, 2)

    def allocate(self) -> "GreedyAllocator":
        print("\n[GreedyAllocator] Allocating to community centers...")
        inventory = self.ranked.to_dict("records")

        for center_id, target in self.centers.items():
            filled = 0.0
            print(f"  -> {center_id:12s} | Target: {target:>10,.0f} cal")

            for item in inventory:
                if item["item_id"] in self.used_ids:
                    continue
                if filled >= target:
                    break   # target reached — stop adding items for this center

                weight = item["total_weight_g"]

                # Saturation check: partial fill when 95% full
                if filled >= SATURATION_THRESHOLD * target:
                    remaining = target - filled
                    cal_per_g = item["calories"] / 100.0
                    if cal_per_g > 0:
                        needed = remaining / cal_per_g
                        if needed <= weight:
                            weight = round(needed, 1)

                cal = self._calories(item, weight)
                self.plan.append({
                    "center_id":              center_id,
                    "item_id":                item["item_id"],
                    "product_name":           item["product_name"],
                    "perishability_category": item["perishability_category"],
                    "allocated_weight_g":     weight,
                    "protein_g":              item["protein_g"],
                    "calories_per_100g":      item["calories"],
                    "calories_contributed":   cal,
                    "hours_to_expiry":        item["hours_to_expiry"],
                    "priority_index":         item["priority_index"],
                })
                self.used_ids.add(item["item_id"])
                filled += cal

            pct = min(filled / target * 100, 100)
            status = "[OK] " if pct >= 99 else ("[WARN]" if pct >= 80 else "[LOW] ")
            print(f"     {status} Filled: {filled:>10,.0f} / {target:,.0f} cal ({pct:.1f}%)")

        return self

    def get_plan(self) -> pd.DataFrame:
        df = pd.DataFrame(self.plan)
        if df.empty:
            return df

        # Add per-center summary columns so the CSV clearly shows
        # whether each center's calorie requirement was met
        center_totals = df.groupby("center_id")["calories_contributed"].sum()
        df["calorie_target"]   = df["center_id"].map(self.centers)
        df["total_filled_cal"] = df["center_id"].map(center_totals)
        df["fulfillment_pct"]  = (
            (df["total_filled_cal"] / df["calorie_target"] * 100)
            .clip(upper=100)
            .round(2)
        )
        df["target_met"] = df["fulfillment_pct"] >= 95.0
        return df


# ══════════════════════════════════════════════════════════════════
# CLASS: RealTimeMonitor
# ══════════════════════════════════════════════════════════════════

class RealTimeMonitor:
    """
    Runs in a background thread.
    Every TICK_INTERVAL_SECONDS (real time) = 1 simulated hour:
      - Decrements hours_to_expiry for all remaining inventory
      - Moves newly expired items (hours_to_expiry <= DISPOSAL_THRESHOLD_HOURS)
        to the disposal log
      - Re-ranks remaining items
      - Re-runs greedy allocation
      - Saves updated CSVs and prints a live status report
    Press Ctrl+C to stop.
    """

    def __init__(self, cleaned: pd.DataFrame, output_dir: str):
        self.inventory   = cleaned.copy()   # live inventory (shrinks over time)
        self.output_dir  = output_dir
        self.tick        = 0                # simulated hours elapsed
        self._stop_event = threading.Event()
        self._lock       = threading.Lock()

        # ── FIX 1 ──────────────────────────────────────────────────────────
        # Load the existing disposal_log.csv written by run_pipeline() so the
        # monitor does NOT overwrite it with an empty DataFrame on the first
        # tick.  Without this, the pipeline's initial disposal entries are
        # permanently lost the moment the monitor saves for the first time.
        disposal_path = os.path.join(output_dir, "disposal_log.csv")
        if os.path.exists(disposal_path):
            try:
                self.disposed = pd.read_csv(disposal_path)
                print(f"  [Monitor] Loaded {len(self.disposed)} existing disposal rows "
                      f"from {disposal_path}")
            except Exception:
                self.disposed = pd.DataFrame()
        else:
            self.disposed = pd.DataFrame()
        # ───────────────────────────────────────────────────────────────────

    def _tick_expiry(self):
        """Decrease every item's hours_to_expiry by 1 (= 1 simulated hour)."""
        with self._lock:
            self.inventory["hours_to_expiry"] = (
                self.inventory["hours_to_expiry"] - 1
            )  # no clip — let it go to 0 so triage catches it

    def _triage(self):
        """Move newly expired items to disposal log."""
        with self._lock:
            expired_mask  = self.inventory["hours_to_expiry"] <= DISPOSAL_THRESHOLD_HOURS
            newly_expired = self.inventory[expired_mask].copy()

            if not newly_expired.empty:
                newly_expired["disposal_reason"]  = "expired_real_time"
                newly_expired["disposed_at_hour"]  = self.tick
                self.disposed = pd.concat(
                    [self.disposed, newly_expired], ignore_index=True
                )
                self.inventory = self.inventory[~expired_mask].copy()

            return len(newly_expired)

    def _rerank(self) -> pd.DataFrame:
        """Re-rank remaining inventory by priority index."""
        with self._lock:
            if self.inventory.empty:
                return pd.DataFrame()
            ranker = InventoryRanker(self.inventory)
            ranker.rank()

            # ── FIX 2 ──────────────────────────────────────────────────────
            # The InventoryRanker runs its own internal _triage(), which can
            # catch any items that slipped through (e.g. rounding edge cases).
            # Those records were previously thrown away; now we capture them
            # and merge them into the monitor's cumulative disposal log so
            # nothing is silently lost.
            extra_disposed = ranker.get_disposed()
            if extra_disposed is not None and not extra_disposed.empty:
                extra_disposed = extra_disposed.copy()
                extra_disposed["disposal_reason"]  = "expired_during_rerank"
                extra_disposed["disposed_at_hour"]  = self.tick
                self.disposed = pd.concat(
                    [self.disposed, extra_disposed], ignore_index=True
                )
            # ───────────────────────────────────────────────────────────────

            return ranker.get_ranked()

    def _reallocate(self, ranked: pd.DataFrame) -> pd.DataFrame:
        """Re-run greedy allocation on fresh ranked inventory."""
        if ranked.empty:
            return pd.DataFrame()
        allocator = GreedyAllocator(ranked, COMMUNITY_CENTERS)
        allocator.allocate()
        return allocator.get_plan()

    def _save(self, ranked: pd.DataFrame, plan: pd.DataFrame):
        """Overwrite CSVs with latest data, then regenerate dashboard charts."""
        disposal_path = os.path.join(self.output_dir, "disposal_log.csv")
        ranked_path   = os.path.join(self.output_dir, "ranked_inventory.csv")
        plan_path     = os.path.join(self.output_dir, "distribution_plan.csv")

        print(f"  [DEBUG] Saving to: {os.path.abspath(self.output_dir)}")
        print(f"  [DEBUG] Disposed rows to write: {len(self.disposed)}")

        try:
            ranked.to_csv(ranked_path, index=False)
            print(f"  [DEBUG] ranked_inventory.csv saved OK")
        except Exception as e:
            print(f"  [DEBUG ERROR] ranked_inventory.csv FAILED: {e}")

        try:
            self.disposed.to_csv(disposal_path, index=False)
            print(f"  [DEBUG] disposal_log.csv -> {os.path.abspath(disposal_path)} "
                  f"({len(self.disposed)} rows)")
        except Exception as e:
            print(f"  [DEBUG ERROR] disposal_log.csv FAILED: {e}")

        if not plan.empty:
            try:
                plan.to_csv(plan_path, index=False)
                print(f"  [DEBUG] distribution_plan.csv saved OK")
            except Exception as e:
                print(f"  [DEBUG ERROR] distribution_plan.csv FAILED: {e}")

        # ── Regenerate dashboard every tick so charts stay live ────
        # Chart 1 reads: self.disposed        (= disposal_log.csv)
        # Chart 2 reads: ranked               (= ranked_inventory.csv)
        # Chart 3 reads: self.disposed + plan (= disposal_log + distribution_plan)
        try:
            generate_charts(self.disposed, ranked, plan,
                            self.output_dir, tick=self.tick)
        except Exception as e:
            print(f"  [DEBUG ERROR] Charts update FAILED: {e}")

        # ── Regenerate HTML dashboard every tick ───────────────────
        try:
            generate_dashboard_html(ranked, plan, self.disposed,
                                    self.output_dir, tick=self.tick)
        except Exception as e:
            print(f"  [DEBUG ERROR] Dashboard HTML update FAILED: {e}")

    def _print_tick_report(self, newly_expired: int, ranked: pd.DataFrame,
                           plan: pd.DataFrame):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"\n{'─'*62}")
        print(f"  [TICK {self.tick:>4}h]  Real time: {ts}")
        print(f"  Items remaining  : {len(self.inventory):,}")
        print(f"  Newly expired    : {newly_expired}")
        print(f"  Total disposed   : {len(self.disposed):,}")

        if not plan.empty:
            for cid, target in COMMUNITY_CENTERS.items():
                sub = plan[plan["center_id"] == cid]
                cal = sub["calories_contributed"].sum() if not sub.empty else 0
                pct = min(cal / target * 100, 100)
                bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                status = "[OK]  " if pct >= 99 else ("[WARN] " if pct >= 80 else "[LOW]  ")
                print(f"  {status} {cid:12s} |{bar}| {pct:5.1f}%")
        else:
            print("  [!!!] Inventory exhausted — no allocation possible.")
        print(f"{'─'*62}")

    def _run_loop(self):
        """Main monitor loop — runs in background thread."""
        print(f"\n[Monitor] Started. Tick = {TICK_INTERVAL_SECONDS}s real → 1h simulated.")
        print(  "[Monitor] Press Ctrl+C to stop.\n")

        while not self._stop_event.is_set():
            time.sleep(TICK_INTERVAL_SECONDS)

            if self._stop_event.is_set():
                break

            self.tick += 1
            self._tick_expiry()
            newly_expired = self._triage()
            ranked        = self._rerank()
            plan          = self._reallocate(ranked)
            self._save(ranked, plan)
            self._print_tick_report(newly_expired, ranked, plan)

            if self.inventory.empty:
                print("\n[Monitor] All inventory expired or allocated. Stopping.")
                self._stop_event.set()
                break

            if MONITOR_HOURS > 0 and self.tick >= MONITOR_HOURS:
                print(f"\n[Monitor] Reached {MONITOR_HOURS}h limit. Stopping.")
                self._stop_event.set()
                break

    def start(self):
        """Start the monitor in a daemon thread."""
        t = threading.Thread(target=self._run_loop, daemon=True)
        t.start()
        return t

    def stop(self):
        self._stop_event.set()


# ══════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════

def extract_if_zip(path: str) -> str:
    if not path.endswith(".zip"):
        return path
    with zipfile.ZipFile(path, "r") as z:
        csvs = [f for f in z.namelist() if f.endswith(".csv")]
        if not csvs:
            raise ValueError("No CSV found inside the ZIP file.")
        z.extract(csvs[0], "/tmp")
        return os.path.join("/tmp", csvs[0])


def load_manual_mapping(path: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_") and v is not None}


def print_banner():
    print("\n" + "=" * 62)
    print("  Zero Hunger Resource Optimizer - Robust Edition")
    print("  SDG 2 | Smart Allocation Engine")
    print("=" * 62)


def print_summary(ranked: pd.DataFrame, disposed: pd.DataFrame, plan: pd.DataFrame):
    print("\n" + "=" * 62)
    print("  FINAL SUMMARY")
    print("=" * 62)
    print(f"  Items ranked           : {len(ranked):,}")
    print(f"  Items disposed/expired : {len(disposed):,}")
    print(f"  Allocation records     : {len(plan):,}")
    print()
    for cid in plan["center_id"].unique():
        sub    = plan[plan["center_id"] == cid]
        cal    = sub["calories_contributed"].sum()
        target = COMMUNITY_CENTERS[cid]
        pct    = min(cal / target * 100, 100)
        status = "[OK]" if pct >= 99 else ("[WARN]" if pct >= 80 else "[LOW]")
        print(f"  {status} {cid:12s} -> {cal:>10,.0f} / {target:,.0f} cal ({pct:.1f}%)")
    print("=" * 62 + "\n")


# ══════════════════════════════════════════════════════════════════
# VISUALIZATION  (static + real-time)
# ══════════════════════════════════════════════════════════════════

# Colour palette — dark theme
_BG        = "#0d1117"   # page background
_PANEL     = "#161b22"   # chart panel background
_BORDER    = "#30363d"   # subtle grid / border
_GREEN     = "#3fb950"   # distributed / healthy
_RED       = "#f85149"   # wasted / expired
_BLUE      = "#58a6ff"   # priority histogram
_YELLOW    = "#d29922"   # mean line / accent
_TEXT      = "#e6edf3"   # primary text
_SUBTEXT   = "#8b949e"   # secondary labels / source lines

# Which output file feeds each chart
CHART_SOURCES = {
    "waste":    "disposal_log.csv",
    "priority": "ranked_inventory.csv",
    "distrib":  "disposal_log.csv  +  distribution_plan.csv",
}


def _style_axis(ax, title: str, source: str,
                xlabel: str = "", ylabel: str = ""):
    """Apply unified dark-theme styling to a single axis."""
    ax.set_facecolor(_PANEL)
    ax.set_title(title, color=_TEXT, fontsize=12,
                 fontweight="bold", pad=14, loc="left")
    ax.set_xlabel(xlabel, color=_SUBTEXT, fontsize=9, labelpad=6)
    ax.set_ylabel(ylabel, color=_SUBTEXT, fontsize=9, labelpad=6)
    ax.tick_params(colors=_SUBTEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(_BORDER)
    ax.yaxis.grid(True, color=_BORDER, linewidth=0.6, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    # Source watermark at bottom-right of each panel
    ax.annotate(f"⬡  {source}", xy=(1, -0.13), xycoords="axes fraction",
                ha="right", va="top", fontsize=7.5, color=_SUBTEXT,
                style="italic")


def generate_charts(disposal_log: pd.DataFrame, ranked: pd.DataFrame,
                    plan: pd.DataFrame, output_dir: str, tick: int = 0):
    """
    Builds a beautiful 3-panel dark-theme dashboard and saves dashboard.png.

    Called once after the initial pipeline run (tick=0), then regenerated
    on every monitor tick so charts stay in sync with live CSV files.

    Panel 1 — Waste by Disposal Reason      ← disposal_log.csv
    Panel 2 — Priority Index Distribution   ← ranked_inventory.csv
    Panel 3 — Distributed vs Wasted Cal     ← disposal_log + distribution_plan
    """

    # ── Calculations ──────────────────────────────────────────────
    total_waste       = (disposal_log["calories"].sum()
                         if not disposal_log.empty and "calories" in disposal_log.columns
                         else 0)
    total_distributed = plan["calories_contributed"].sum() if not plan.empty else 0
    total_supply      = total_waste + total_distributed
    waste_pct         = (total_waste / total_supply * 100) if total_supply > 0 else 0
    efficiency        = 100 - waste_pct
    tick_label        = f"TICK  {tick:>4}h" if tick > 0 else "INITIAL  RUN"

    # ── Canvas ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 7.5), facecolor=_BG)

    # Header band
    fig.text(0.5, 0.97,
             "ZERO HUNGER RESOURCE OPTIMIZER  ·  SDG 2  ·  LIVE DASHBOARD",
             ha="center", va="top", color=_TEXT,
             fontsize=14, fontweight="bold")
    fig.text(0.5, 0.91,
             f"{tick_label}     |     "
             f"Efficiency  {efficiency:.1f}%     |     "
             f"Waste  {waste_pct:.1f}%     |     "
             f"Items remaining  {len(ranked):,}",
             ha="center", va="top", color=_SUBTEXT, fontsize=10)

    # Thin separator line under header
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.885, 0.885],
                              transform=fig.transFigure,
                              color=_BORDER, linewidth=0.8))

    # 3 equal axes with breathing room
    axes = [fig.add_axes([0.05 + i * 0.325, 0.12, 0.28, 0.72])
            for i in range(3)]

    # ── Chart 1: Waste by Disposal Reason ─────────────────────────
    if not disposal_log.empty and "disposal_reason" in disposal_log.columns:
        category_waste = disposal_log.groupby("disposal_reason")["calories"].sum()
    else:
        category_waste = pd.Series({"No disposals yet": 0})

    bar_colors = [_RED if "expired" in str(k).lower() else _YELLOW
                  for k in category_waste.index]
    bars = axes[0].bar(range(len(category_waste)), category_waste.values,
                       color=bar_colors, edgecolor=_BG, linewidth=1.2,
                       width=0.55, zorder=3)

    for bar, val in zip(bars, category_waste.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + max(category_waste.values) * 0.02,
                     f"{int(val):,}", ha="center", va="bottom",
                     color=_TEXT, fontsize=10, fontweight="bold")

    axes[0].set_xticks(range(len(category_waste)))
    axes[0].set_xticklabels(
        [k.replace("_", " ").title() for k in category_waste.index],
        color=_SUBTEXT, fontsize=9)
    _style_axis(axes[0],
                "Waste by Disposal Reason",
                CHART_SOURCES["waste"],
                ylabel="Calories Lost")

    # ── Chart 2: Priority Index Distribution ──────────────────────
    if not ranked.empty and "priority_index" in ranked.columns:
        n, bins, patches = axes[1].hist(
            ranked["priority_index"], bins=25,
            color=_BLUE, edgecolor=_BG, linewidth=0.6, zorder=3)

        # Gradient colour: darker at low end, brighter at high end
        max_n = max(n) if max(n) > 0 else 1
        for patch, height in zip(patches, n):
            alpha = 0.45 + 0.55 * (height / max_n)
            patch.set_alpha(alpha)

        mean_val = ranked["priority_index"].mean()
        axes[1].axvline(mean_val, color=_YELLOW, linestyle="--",
                        linewidth=1.8, zorder=4)
        axes[1].text(mean_val, axes[1].get_ylim()[1] * 0.92,
                     f" mean\n {mean_val:.1f}",
                     color=_YELLOW, fontsize=8.5, va="top")

    _style_axis(axes[1],
                f"Priority Index Distribution",
                CHART_SOURCES["priority"],
                xlabel="Priority Index  (protein × cal ÷ hours)",
                ylabel="Item Count")

    # ── Chart 3: Distributed vs Wasted Calories ───────────────────
    labels  = ["Distributed", "Wasted"]
    values  = [total_distributed, total_waste]
    colors  = [_GREEN, _RED]
    x       = [0, 1]

    for xi, val, col, label in zip(x, values, colors, labels):
        axes[2].bar(xi, val, color=col, edgecolor=_BG,
                    linewidth=1.2, width=0.45, zorder=3,
                    alpha=0.92)
        # Value label above bar
        axes[2].text(xi, val + max(values) * 0.02,
                     f"{int(val):,}",
                     ha="center", va="bottom",
                     color=_TEXT, fontsize=11, fontweight="bold")
        # Percentage badge inside bar
        if val > 0 and total_supply > 0:
            pct = val / total_supply * 100
            axes[2].text(xi, val * 0.5, f"{pct:.1f}%",
                         ha="center", va="center",
                         color="white", fontsize=13, fontweight="bold",
                         alpha=0.85)

    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, color=_SUBTEXT, fontsize=10)
    _style_axis(axes[2],
                "Distributed vs Wasted Calories",
                CHART_SOURCES["distrib"],
                ylabel="Total Calories")

    # ── Footer ────────────────────────────────────────────────────
    fig.text(0.5, 0.015,
             f"Generated  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}  "
             f"·  Zero Hunger Optimizer  ·  SDG 2",
             ha="center", color=_SUBTEXT, fontsize=8)

    # ── Save ──────────────────────────────────────────────────────
    chart_path = os.path.join(output_dir, "dashboard.png")
    plt.savefig(chart_path, dpi=160, bbox_inches="tight", facecolor=_BG)
    plt.close()

    print(f"  [Charts] dashboard.png updated  "
          f"(tick={tick}, waste={waste_pct:.1f}%, efficiency={efficiency:.1f}%)")


# ══════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def generate_dashboard_html(ranked: pd.DataFrame, plan: pd.DataFrame,
                            disposal_log: pd.DataFrame, output_dir: str,
                            tick: int = 0):
    """
    Generates a fresh zero_hunger_dashboard.html in output_dir by embedding
    live data from the current run.  Called automatically at the end of
    run_pipeline() and after every RealTimeMonitor tick.
    """
    import base64

    # ── Embed dashboard.png as base64 ──────────────────────────────
    chart_path = os.path.join(output_dir, "dashboard.png")
    chart_b64  = ""
    if os.path.exists(chart_path):
        with open(chart_path, "rb") as f:
            chart_b64 = base64.b64encode(f.read()).decode()

    # ── KPI numbers ────────────────────────────────────────────────
    total_cal_target   = sum(COMMUNITY_CENTERS.values())
    total_cal_dist     = plan["calories_contributed"].sum() if not plan.empty else 0
    total_cal_wasted   = (disposal_log["calories"].sum()
                          if not disposal_log.empty and "calories" in disposal_log.columns
                          else 0)
    total_supply       = total_cal_dist + total_cal_wasted
    waste_pct          = (total_cal_wasted / total_supply * 100) if total_supply > 0 else 0
    efficiency_pct     = 100 - waste_pct
    items_ranked       = len(ranked)
    items_disposed     = len(disposal_log)
    allocations        = len(plan)
    cal_dist_label     = f"{total_cal_dist/1000:.0f}K"
    tick_label         = f"Tick {tick}" if tick > 0 else "Initial Run"
    generated_at       = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Center fulfillment bars ────────────────────────────────────
    center_html = ""
    for cid, target in COMMUNITY_CENTERS.items():
        if not plan.empty and cid in plan["center_id"].values:
            filled = plan[plan["center_id"] == cid]["calories_contributed"].sum()
        else:
            filled = 0
        pct   = min(filled / target * 100, 100)
        badge = '<span class="badge-green">✓ TARGET MET</span>' if pct >= 95 else \
                '<span class="badge-yellow">⚠ PARTIAL</span>'
        center_html += f"""
      <div class="center-card">
        <div class="center-name">{cid}</div>
        <div class="progress-bar">
          <div class="progress-fill" style="width:{pct:.1f}%"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--sub);margin-top:4px">
          <span>{filled:,.0f} / {target:,.0f} cal</span>
          <span>{pct:.1f}%</span>
        </div>
        <div style="margin-top:6px">{badge}</div>
      </div>"""

    # ── Distribution table rows ────────────────────────────────────
    dist_rows = ""
    if not plan.empty:
        for _, row in plan.iterrows():
            if row["calories_contributed"] <= 0:
                continue
            met = '<span class="badge-green">✓ MET</span>' if row.get("target_met", True) \
                  else '<span class="badge-red">✗ UNMET</span>'
            dist_rows += (
                f"<tr>"
                f"<td>{row['center_id']}</td>"
                f"<td>{row['item_id']}</td>"
                f"<td>{row['product_name']}</td>"
                f"<td>{row['calories_contributed']:,.2f}</td>"
                f"<td>{int(row['hours_to_expiry'])}</td>"
                f"<td>{row['priority_index']:,.2f}</td>"
                f"<td>{met}</td>"
                f"</tr>\n"
            )

    # ── Disposal table rows ────────────────────────────────────────
    disp_rows = ""
    if not disposal_log.empty:
        for _, row in disposal_log.iterrows():
            reason = row.get("disposal_reason", "expired")
            disposed_at = row.get("disposed_at_tick", "—")
            disp_rows += (
                f"<tr>"
                f"<td>{row.get('item_id','—')}</td>"
                f"<td>{row.get('product_name','—')}</td>"
                f"<td>{row.get('calories', 0):.2f}</td>"
                f"<td>{int(row.get('hours_to_expiry', 0))}</td>"
                f"<td>{reason}</td>"
                f"<td>{disposed_at}</td>"
                f"</tr>\n"
            )

    # ── Ranked inventory table rows (top 50) ───────────────────────
    inv_rows = ""
    if not ranked.empty:
        for _, row in ranked.head(50).iterrows():
            pcat  = row.get("perishability_category", "perishable")
            badge_cls = "badge-red" if pcat == "perishable" else "badge-blue"
            inv_rows += (
                f"<tr>"
                f"<td>{row.get('item_id','—')}</td>"
                f"<td>{row.get('product_name','—')}</td>"
                f"<td>{row.get('protein_g', 0):.2f}</td>"
                f"<td>{row.get('calories', 0):.2f}</td>"
                f"<td>{int(row.get('hours_to_expiry', 0))}</td>"
                f"<td><span class=\"{badge_cls}\">{pcat}</span></td>"
                f"<td>{row.get('priority_index', 0):,.2f}</td>"
                f"</tr>\n"
            )

    # ── Chart image tag ────────────────────────────────────────────
    chart_tag = (f'<img class="dashboard-img" src="data:image/png;base64,{chart_b64}" alt="Dashboard Charts">'
                 if chart_b64 else
                 '<p style="color:var(--sub);text-align:center">dashboard.png not found — run the pipeline first.</p>')

    # ── Full HTML ──────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Zero Hunger Resource Optimizer — Dashboard</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Syne:wght@700;800&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg:     #0d1117;
      --panel:  #161b22;
      --border: #30363d;
      --green:  #3fb950;
      --red:    #f85149;
      --blue:   #58a6ff;
      --yellow: #d29922;
      --text:   #e6edf3;
      --sub:    #8b949e;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0 }}
    body {{ background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif;
            font-size: 13px; padding: 24px }}
    h1   {{ font-family: 'Syne', sans-serif; font-size: 22px; font-weight: 800 }}
    h2   {{ font-family: 'Syne', sans-serif; font-size: 15px; font-weight: 700;
            color: var(--sub); text-transform: uppercase; letter-spacing: .06em;
            margin: 28px 0 12px }}
    .header      {{ display: flex; align-items: center; gap: 16px; margin-bottom: 28px }}
    .sdg-badge   {{ background: #1f6feb22; border: 1px solid #1f6feb; color: #58a6ff;
                    border-radius: 4px; padding: 3px 10px; font-size: 11px; font-weight: 600 }}
    .meta        {{ margin-left: auto; font-size: 11px; color: var(--sub); text-align: right }}
    .kpi-grid    {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin-bottom: 8px }}
    .kpi-card    {{ background: var(--panel); border: 1px solid var(--border);
                    border-radius: 8px; padding: 14px 16px }}
    .kpi-label   {{ font-size: 10px; color: var(--sub); text-transform: uppercase;
                    letter-spacing: .08em; margin-bottom: 8px }}
    .kpi-value   {{ font-family: 'Syne', sans-serif; font-size: 28px; font-weight: 800 }}
    .centers-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px }}
    .center-card {{ background: var(--panel); border: 1px solid var(--border);
                    border-radius: 8px; padding: 14px 16px }}
    .center-name {{ font-family: 'Syne', sans-serif; font-size: 13px; font-weight: 700;
                    margin-bottom: 6px }}
    .progress-bar  {{ background: var(--border); border-radius: 4px; height: 6px; overflow: hidden }}
    .progress-fill {{ background: var(--green); height: 100%; border-radius: 4px;
                      transition: width .4s ease }}
    .section     {{ background: var(--panel); border: 1px solid var(--border);
                    border-radius: 8px; padding: 20px; margin-bottom: 16px; overflow-x: auto }}
    .dashboard-img {{ width: 100%; border-radius: 6px; display: block }}
    table        {{ width: 100%; border-collapse: collapse }}
    th           {{ text-align: left; padding: 8px 12px; font-size: 11px; font-weight: 600;
                    color: var(--sub); text-transform: uppercase; letter-spacing: .05em;
                    border-bottom: 1px solid var(--border) }}
    td           {{ padding: 7px 12px; border-bottom: 1px solid #21262d; font-size: 12px }}
    tr:last-child td {{ border-bottom: none }}
    tr:hover td  {{ background: #1c2128 }}
    .badge-green {{ background: #3fb95022; color: #3fb950; border: 1px solid #3fb95044;
                    border-radius: 4px; padding: 2px 7px; font-size: 11px; white-space: nowrap }}
    .badge-red   {{ background: #f8514922; color: #f85149; border: 1px solid #f8514944;
                    border-radius: 4px; padding: 2px 7px; font-size: 11px; white-space: nowrap }}
    .badge-blue  {{ background: #58a6ff22; color: #58a6ff; border: 1px solid #58a6ff44;
                    border-radius: 4px; padding: 2px 7px; font-size: 11px; white-space: nowrap }}
    .badge-yellow {{ background: #d2992222; color: #d29922; border: 1px solid #d2992244;
                    border-radius: 4px; padding: 2px 7px; font-size: 11px; white-space: nowrap }}
    .tabs        {{ display: flex; gap: 4px; margin-bottom: 0; border-bottom: 1px solid var(--border) }}
    .tab         {{ padding: 8px 16px; cursor: pointer; font-size: 12px; font-weight: 500;
                    color: var(--sub); border-radius: 6px 6px 0 0; user-select: none }}
    .tab.active  {{ background: var(--panel); color: var(--text); border: 1px solid var(--border);
                    border-bottom: 1px solid var(--panel); margin-bottom: -1px }}
    .tab-content {{ display: none }}
    .tab-content.active {{ display: block }}
    footer       {{ margin-top: 32px; text-align: center; font-size: 11px; color: var(--sub) }}
  </style>
</head>
<body>

  <div class="header">
    <div>
      <div style="font-size:11px;color:var(--sub);margin-bottom:4px">ZERO HUNGER RESOURCE OPTIMIZER</div>
      <h1>Distribution Dashboard</h1>
    </div>
    <span class="sdg-badge">SDG 2</span>
    <div class="meta">
      <div>{tick_label}</div>
      <div>Generated: {generated_at}</div>
      <div style="margin-top:2px">Data: ranked_inventory.csv · disposal_log.csv · distribution_plan.csv · dashboard.png</div>
    </div>
  </div>

  <!-- KPI Cards -->
  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Efficiency</div>
      <div class="kpi-value" style="color:var(--green)">{efficiency_pct:.1f}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Food Waste</div>
      <div class="kpi-value" style="color:var(--red)">{waste_pct:.1f}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Items Ranked</div>
      <div class="kpi-value" style="color:var(--blue)">{items_ranked:,}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Disposed</div>
      <div class="kpi-value" style="color:var(--yellow)">{items_disposed:,}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Cal Distributed</div>
      <div class="kpi-value" style="color:var(--green)">{cal_dist_label}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Allocations</div>
      <div class="kpi-value" style="color:var(--blue)">{allocations:,}</div>
    </div>
  </div>

  <!-- Center Fulfillment -->
  <h2>Community Center Fulfillment</h2>
  <div class="centers-grid">
    {center_html}
  </div>

  <!-- Charts -->
  <h2>Charts</h2>
  <div class="section">
    {chart_tag}
  </div>

  <!-- Tabbed tables -->
  <h2>Data Tables</h2>
  <div class="tabs">
    <div class="tab active" onclick="switchTab(event,'distribution')">Distribution Plan</div>
    <div class="tab" onclick="switchTab(event,'disposal')">Disposal Log</div>
    <div class="tab" onclick="switchTab(event,'inventory')">Ranked Inventory (Top 50)</div>
  </div>
  <div class="section" style="border-top:none;border-radius:0 0 8px 8px">

    <div id="tab-distribution" class="tab-content active">
      <table>
        <thead><tr>
          <th>Center</th><th>Item ID</th><th>Product</th>
          <th>Cal Contributed</th><th>Hours Left</th><th>Priority</th><th>Target Met</th>
        </tr></thead>
        <tbody>{dist_rows}</tbody>
      </table>
    </div>

    <div id="tab-disposal" class="tab-content">
      <table>
        <thead><tr>
          <th>Item ID</th><th>Product</th><th>Calories</th>
          <th>Hours Left</th><th>Reason</th><th>Disposed At (h)</th>
        </tr></thead>
        <tbody>{disp_rows}</tbody>
      </table>
    </div>

    <div id="tab-inventory" class="tab-content">
      <table>
        <thead><tr>
          <th>Item ID</th><th>Product</th><th>Protein(g)</th>
          <th>Calories</th><th>Hours Left</th><th>Type</th><th>Priority Index</th>
        </tr></thead>
        <tbody>{inv_rows}</tbody>
      </table>
    </div>

  </div>

  <footer>Zero Hunger Resource Optimizer &nbsp;·&nbsp; SDG 2 &nbsp;·&nbsp; {generated_at}</footer>

  <script>
    function switchTab(e, name) {{
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
      e.target.classList.add('active');
      document.getElementById('tab-' + name).classList.add('active');
    }}
  </script>

</body>
</html>"""

    out_path = os.path.join(output_dir, "zero_hunger_dashboard.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  [Dashboard] zero_hunger_dashboard.html updated  (tick={tick})")


def run_pipeline(input_path: str, output_dir: str = "outputs",
                 manual_mapping: dict = None, gen_mapping: bool = False):

    os.makedirs(output_dir, exist_ok=True)
    print_banner()

    # 1. Load
    csv_path = extract_if_zip(input_path)
    print(f"\n[1/5] Loading: {csv_path}")
    raw = pd.read_csv(csv_path, low_memory=False)
    print(f"  Rows: {len(raw):,}   Columns: {list(raw.columns)}")

    # 2. Generate mapping template if requested
    if gen_mapping:
        detector = SchemaDetector(list(raw.columns))
        template = detector.generate_mapping_template(list(raw.columns))
        tpl_path = os.path.join(output_dir, "column_mapping_template.json")
        with open(tpl_path, "w") as f:
            json.dump(template, f, indent=2)
        print(f"\n  [OK] Mapping template saved -> {tpl_path}")
        print("  Edit it and re-run with: --mapping column_mapping_template.json\n")
        return

    # 3. Schema detection
    print("\n[2/5] Detecting schema...")
    detector = SchemaDetector(list(raw.columns), manual_mapping or {})
    detector.detect()
    detector.print_report()

    if detector.has_errors():
        print("\n[ERR] FATAL: Cannot find 'product_name' or equivalent column.")
        print("  Run with --gen_mapping, fill in the JSON, then re-run with --mapping.\n")
        sys.exit(1)

    mapping = detector.get_mapping_dict()

    # Save detected mapping so user can review/reuse it
    with open(os.path.join(output_dir, "detected_mapping.json"), "w") as f:
        json.dump(mapping, f, indent=2)

    # 4. Clean
    print("\n[3/5] Cleaning and augmenting data...")
    cleaner = DataCleaner(raw, mapping)
    cleaner.clean()
    cleaner.print_synthesis_report()
    cleaned = cleaner.get()

    # 5. Rank
    print("[4/5] Ranking inventory (Merge Sort)...")
    ranker = InventoryRanker(cleaned)
    ranker.rank()
    ranked   = ranker.get_ranked()
    disposed = ranker.get_disposed()

    disp_cols = ["item_id", "product_name", "category_id", "publication_date",
                 "protein_g", "calories", "total_weight_g",
                 "hours_to_expiry", "perishability_category", "disposal_reason"]
    disposal_log = disposed[[c for c in disp_cols if c in disposed.columns]]

    # 6. Allocate
    print("\n[5/5] Greedy allocation to community centers...")
    allocator = GreedyAllocator(ranked, COMMUNITY_CENTERS)
    allocator.allocate()
    plan = allocator.get_plan()

    # Save outputs
    ranked.to_csv(os.path.join(output_dir, "ranked_inventory.csv"),   index=False)
    disposal_log.to_csv(os.path.join(output_dir, "disposal_log.csv"), index=False)
    plan.to_csv(os.path.join(output_dir, "distribution_plan.csv"),    index=False)

    print(f"\n  Outputs saved to: {output_dir}/")
    print(f"    ranked_inventory.csv   ({len(ranked):,} rows)")
    print(f"    disposal_log.csv       ({len(disposal_log):,} rows)")
    print(f"    distribution_plan.csv  ({len(plan):,} rows)")
    print(f"    detected_mapping.json  (review auto-detected column map)")

    print_summary(ranked, disposal_log, plan)

    # Generate initial dashboard charts (tick=0 = pipeline run)
    generate_charts(disposal_log, ranked, plan, output_dir, tick=0)

    # Generate live HTML dashboard
    generate_dashboard_html(ranked, plan, disposal_log, output_dir, tick=0)

    return cleaned, ranked, disposal_log, plan


def run_monitor(input_path: str, output_dir: str = "outputs",
                manual_mapping: dict = None):
    """
    Runs the full pipeline once, then launches RealTimeMonitor
    using the CLEANED inventory (correct architecture).
    """

    # Run initial pipeline
    result = run_pipeline(input_path, output_dir, manual_mapping)

    if result is None:
        return

    cleaned, ranked, disposal_log, plan = result

    # FIX: Seed the monitor from `ranked` — NOT `cleaned`.
    # `ranked` holds the exact hours_to_expiry values that were saved to
    # ranked_inventory.csv.  `cleaned` would re-synthesize fresh values from
    # the same fixed seed, making the monitor's countdown inconsistent with
    # what was written to disk.  We also add back any items that the initial
    # pipeline already sent to disposal so the monitor starts from the full
    # picture, but we only countdown items that are still valid (hours > 0).
    seed_inventory = ranked.copy()

    print("\n[Monitor] Starting from ranked_inventory.csv values...")
    print("  Initial item count:", len(seed_inventory))
    print("  Minimum expiry:", seed_inventory["hours_to_expiry"].min())
    print("  Maximum expiry:", seed_inventory["hours_to_expiry"].max())

    # RealTimeMonitor.__init__ will load the existing disposal_log.csv
    # (written above) so the pipeline's initial disposal rows are preserved.
    monitor = RealTimeMonitor(seed_inventory, output_dir)
    thread  = monitor.start()

    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\n[Monitor] Ctrl+C received — shutting down gracefully...")
        monitor.stop()
        thread.join(timeout=2)
        print("[Monitor] Final outputs saved. Goodbye.\n")


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Zero Hunger Resource Optimizer (Robust Edition)"
    )
    parser.add_argument("--input",         required=True, help="Raw food CSV or ZIP")
    parser.add_argument("--output_dir",    default="outputs", help="Output directory")
    parser.add_argument("--mapping",       default=None,
                        help="JSON column-mapping file to override auto-detection")
    parser.add_argument("--gen_mapping",   action="store_true",
                        help="Generate a blank mapping template JSON and exit")
    parser.add_argument("--monitor",       action="store_true",
                        help="Enable real-time expiry monitoring after initial run")
    parser.add_argument("--tick_interval", type=int, default=TICK_INTERVAL_SECONDS,
                        help=f"Seconds per simulated hour (default: {TICK_INTERVAL_SECONDS})")
    parser.add_argument("--monitor_hours", type=int, default=MONITOR_HOURS,
                        help="Stop after N simulated hours (0 = run until Ctrl+C)")
    args = parser.parse_args()

    # Apply CLI overrides to config
    TICK_INTERVAL_SECONDS = args.tick_interval
    MONITOR_HOURS         = args.monitor_hours

    manual_mapping = load_manual_mapping(args.mapping) if args.mapping else None

    if args.monitor:
        run_monitor(args.input, args.output_dir, manual_mapping)
    else:
        run_pipeline(args.input, args.output_dir, manual_mapping, args.gen_mapping)