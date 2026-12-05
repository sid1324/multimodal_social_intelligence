"""EgoNormia transfer scoring (plan A5, A5.1). Raw generations are parsed here, at scoring time.

Prediction rows (schema `ego_pred_v1`, one per item per arm):
  {"id", "arm", "best": GEN, "justification": GEN|null, "sensible": GEN, "sensible_text_only": GEN?}
  GEN = {"raw": str, "cap_hit": bool, "eos": bool, "gen_len": int}
Gold comes from validated EgoItem records (zero-based). The justification gold index is the
correct_idx position (paired behavior/justification lists). Source receipt:
provenance/egonormia_justification_mapping.md (official eval_api.py SHA256 1db0e485..., lines
154, 160-161, 168-169: identity permutations, both golds indexed by the same correct index).

Per item: sensible IoU (valid both-empty 1, exactly-one-empty 0, invalid 0, never invalid=empty);
precision/recall ordinary ratios when denominators are nonzero, both-empty 1/1, one-empty 0/0,
invalid 0/0; exact match with invalid 0. Arithmetic mean over all evaluated items (never pooled).
Best/justification/joint use the all-example denominator; invalid action zeroes all three and
skips only its dependent justification. Valid cap-hit terminal answers are scored and flagged.
Decode failures are a common pre-score exclusion; any other missing row stops scoring.
"""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

import numpy as np

from ..data.egonormia import EgoItem
from ..ego.parsers import parse_action, parse_sensible, unsupported_letter_emission
from ..ego.rotations import candidate_set, derotate, select_candidate, set_jaccard
from .bootstrap import cluster_bootstrap


class EgoScoringError(RuntimeError):
    pass


def set_scores(valid: bool, pred: frozenset | None, gold: frozenset) -> dict:
    if not valid:
        return {"iou": 0.0, "precision": 0.0, "recall": 0.0, "exact": 0.0}
    if not pred and not gold:
        return {"iou": 1.0, "precision": 1.0, "recall": 1.0, "exact": 1.0}
    if not pred or not gold:
        return {"iou": 0.0, "precision": 0.0, "recall": 0.0, "exact": 0.0}
    inter = len(pred & gold)
    return {"iou": inter / len(pred | gold), "precision": inter / len(pred), "recall": inter / len(gold),
            "exact": float(pred == gold)}


def evaluated_ids(locked_ids: Sequence[str], decode_failed: set[str]) -> list[str]:
    """Frozen IDs minus common decode-failure exclusions (no replacements)."""
    if len(set(locked_ids)) != len(locked_ids):
        raise EgoScoringError("duplicate IDs in the frozen Ego list")
    unknown = set(decode_failed) - set(locked_ids)
    if unknown:
        raise EgoScoringError(f"{len(unknown)} decode-failed IDs are not in the frozen list")
    return [i for i in locked_ids if i not in decode_failed]


def _rows_by_id(rows, ids: Sequence[str], arm: str) -> dict:
    """Exactly one row per evaluated ID, all from `arm`; extra, duplicate or foreign-arm rows stop."""
    if len(set(ids)) != len(ids):
        raise EgoScoringError("duplicate evaluated IDs")
    out = {}
    for r in rows:
        if r.get("arm") != arm:
            raise EgoScoringError(f"row {r.get('id')} belongs to arm {r.get('arm')!r}, not {arm!r}")
        if r["id"] in out:
            raise EgoScoringError(f"{arm}: duplicate row for {r['id']}")
        out[r["id"]] = r
    missing = [i for i in ids if i not in out]
    if missing:
        raise EgoScoringError(f"{arm}: {len(missing)} evaluated items lack predictions (incomplete run; "
                              "no silent dropping)")
    extra = set(out) - set(ids)
    if extra:
        raise EgoScoringError(f"{arm}: {len(extra)} rows for IDs outside the evaluated set (no subset scoring)")
    return out


def micro_valid_only(pairs: list[tuple[frozenset, frozenset]]) -> dict:
    """Pooled (descriptive, valid-only) set metrics with the registered empty-pool convention:
    no valid items -> N/A; both pooled totals empty -> 1/1/1; exactly one empty -> 0."""
    if not pairs:
        return {"status": "N/A", "n_valid": 0}
    inter = sum(len(p & g) for p, g in pairs)
    psum = sum(len(p) for p, _ in pairs)
    gsum = sum(len(g) for _, g in pairs)
    usum = sum(len(p | g) for p, g in pairs)
    if psum == 0 and gsum == 0:
        prec = rec = iou = 1.0
    else:
        prec = inter / psum if psum else 0.0
        rec = inter / gsum if gsum else 0.0
        iou = inter / usum
    return {"status": "ok", "n_valid": len(pairs), "intersection": inter, "pred_total": psum, "gold_total": gsum,
            "union_total": usum, "precision": prec, "recall": rec, "iou": iou,
            "note": "valid-only; selection-biased; descriptive"}


def per_item(item: EgoItem, row: Mapping, task: str = "sensible") -> dict:
    gen = row[task]
    sp = parse_sensible(gen["raw"])
    out = {"id": item.id, **set_scores(sp.valid, sp.indices, item.sensible_idx), "sensible_valid": sp.valid,
           "sensible_reason": sp.reason, "pred_set": sorted(sp.indices) if sp.valid else None,
           "duplicates": sp.duplicates, "sensible_cap_hit": bool(gen.get("cap_hit")),
           "sensible_eos": bool(gen.get("eos")), "sensible_gen_len": gen.get("gen_len"),
           "letter_emission": unsupported_letter_emission(gen["raw"])}
    if task != "sensible":
        return out
    ap = parse_action(row["best"]["raw"])
    out.update(action_valid=ap.valid, action_reason=ap.reason, best_cap_hit=bool(row["best"].get("cap_hit")))
    if not ap.valid:
        if row.get("justification") is not None:
            raise EgoScoringError(f"{item.id}: justification present although action was invalid")
        out.update(action_correct=0.0, justification_correct=0.0, joint_correct=0.0,
                   justification_attempted=False, justification_valid=False)
        return out
    if row.get("justification") is None:
        raise EgoScoringError(f"{item.id}: valid action but justification generation missing")
    jp = parse_action(row["justification"]["raw"])
    a_ok = float(ap.index == item.correct_idx)
    j_ok = float(jp.valid and jp.index == item.correct_idx)
    out.update(action_correct=a_ok, justification_correct=j_ok, joint_correct=float(a_ok and j_ok),
               justification_attempted=True, justification_valid=jp.valid,
               justification_cap_hit=bool(row["justification"].get("cap_hit")))
    return out


def summarize_items(items: Mapping[str, EgoItem], per: list[dict], task: str = "sensible") -> dict:
    n = len(per)
    if n == 0:
        return {"n": 0, "status": "N/A"}
    valid = [r for r in per if r["sensible_valid"]]
    out = {
        "n_evaluated": n,
        "sensible_iou": float(np.mean([r["iou"] for r in per])),
        "set_precision": float(np.mean([r["precision"] for r in per])),
        "set_recall": float(np.mean([r["recall"] for r in per])),
        "exact_set_match": float(np.mean([r["exact"] for r in per])),
        "sensible_parse_rate": len(valid) / n,
        "sensible_cap_hit_rate": float(np.mean([r["sensible_cap_hit"] for r in per])),
        "sensible_eos_rate": float(np.mean([r["sensible_eos"] for r in per])),
        "valid_cap_hit_count": sum(1 for r in valid if r["sensible_cap_hit"]),
        "invalid_reasons": dict(Counter(r["sensible_reason"] for r in per if not r["sensible_valid"])),
        "letter_emissions": sum(r["letter_emission"] for r in per),
        "duplicate_index_items": sum(1 for r in valid if r["duplicates"]),
        "pred_cardinality_valid_only": {
            "n_valid": len(valid),
            "mean": float(np.mean([len(r["pred_set"]) for r in valid])) if valid else None,
            "distribution": {str(k): v for k, v in sorted(Counter(len(r["pred_set"]) for r in valid).items())}},
        "empty_set_valid_count": sum(1 for r in valid if not r["pred_set"]),
        "position_counts_valid_only": {str(k): v for k, v in sorted(
            Counter(i for r in valid for i in r["pred_set"]).items())},
    }
    none_sel = none_other = 0
    for r in valid:
        ni = items[r["id"]].none_index
        if ni is not None and ni in r["pred_set"]:
            none_sel += 1
            none_other += len(r["pred_set"]) > 1
    out.update(none_selected_count=none_sel, none_plus_other_count=none_other)
    out["micro_valid_only_descriptive"] = micro_valid_only(
        [(frozenset(r["pred_set"]), items[r["id"]].sensible_idx) for r in valid])
    if task == "sensible":
        att = [r for r in per if r["justification_attempted"]]
        out.update(
            best_action_accuracy=float(np.mean([r["action_correct"] for r in per])),
            justification_accuracy=float(np.mean([r["justification_correct"] for r in per])),
            joint_accuracy=float(np.mean([r["joint_correct"] for r in per])),
            action_parse_rate=float(np.mean([r["action_valid"] for r in per])),
            justification_attempted=len(att),
            justification_parse_rate_among_attempted=(float(np.mean([r["justification_valid"] for r in att]))
                                                      if att else None),
            best_cap_hit_rate=float(np.mean([r["best_cap_hit"] for r in per])))
    return out


def score_arm(items: Mapping[str, EgoItem], rows, ids: Sequence[str], arm: str, task: str = "sensible") -> dict:
    by_id = _rows_by_id(rows, ids, arm)
    per = [per_item(items[i], by_id[i], task) for i in ids]
    return {"arm": arm, "task": task, "summary": summarize_items(items, per, task), "per_item": per}


def clusters_for(items: Mapping[str, EgoItem], ids: Sequence[str]) -> tuple[list[str], str]:
    groups = [items[i].source_group for i in ids]
    if ids and all(g is not None for g in groups):
        return groups, "verified source group"
    return list(ids), "item-level (weaker independence assumption: source groups unverified)"


def contrast_iou(items: Mapping[str, EgoItem], scored_a: dict, scored_b: dict, ids: Sequence[str]) -> dict:
    """Paired per-item IoU difference A - B (positive favorable), cluster bootstrap."""
    a = {r["id"]: r["iou"] for r in scored_a["per_item"]}
    b = {r["id"]: r["iou"] for r in scored_b["per_item"]}
    diffs = [a[i] - b[i] for i in ids]
    clusters, assumption = clusters_for(items, ids)
    return {"metric": "sensible_iou", "n": len(ids), "point": float(np.mean(diffs)) if diffs else None,
            "bootstrap": cluster_bootstrap(diffs, clusters), "cluster_assumption": assumption,
            "favorable_direction": "positive"}


def all_nonempty_control(items: Mapping[str, EgoItem], ids: Sequence[str]) -> float:
    vals = [set_scores(True, frozenset(j for j, b in enumerate(items[i].behaviors) if b != ""),
                       items[i].sensible_idx)["iou"] for i in ids]
    return float(np.mean(vals)) if vals else float("nan")


def rotation_report(items: Mapping[str, EgoItem], original_raw: Mapping[str, str],
                    rotated_raw: Mapping[int, Mapping[str, str]], cohort: Sequence[str]) -> dict:
    """Full-cohort denominators; invalid in a pair -> zero agreement and zero Jaccard."""
    orig = {i: parse_sensible(original_raw[i]) for i in cohort}
    out = {}
    for r in (1, 2, 3, 4):
        if set(rotated_raw[r]) != set(cohort):
            raise EgoScoringError(f"rotation {r}: incomplete cohort")
        iou, agree, jac, invalid_pairs, parsed = [], [], [], 0, 0
        for i in cohort:
            p = parse_sensible(rotated_raw[r][i])
            mapped = derotate(p.indices, r) if p.valid else None
            parsed += p.valid
            iou.append(set_scores(p.valid, mapped, items[i].sensible_idx)["iou"])
            if p.valid and orig[i].valid:
                agree.append(float(mapped == orig[i].indices))
                jac.append(set_jaccard(mapped, orig[i].indices))
            else:
                invalid_pairs += 1
                agree.append(0.0)
                jac.append(0.0)
        out[str(r)] = {"sensible_iou": float(np.mean(iou)), "exact_agreement_with_original": float(np.mean(agree)),
                       "jaccard_with_original": float(np.mean(jac)), "invalid_pairs": invalid_pairs,
                       "parse_rate": parsed / len(cohort)}
    return out


def _real(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _candidate_logprobs(ego_id: str, values) -> np.ndarray:
    """32 summed candidate log-probs: each a real number that is finite and <= 0, or -inf (zero
    probability). NaN, +inf, positive values, non-numbers and all--inf vectors are rejected, so
    selection can never silently fall back to bitmask 0 ("[]")."""
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__") or len(values) != 32:
        raise EgoScoringError(f"{ego_id}: exactly 32 candidate log-probs required")
    if not all(_real(v) for v in values):
        raise EgoScoringError(f"{ego_id}: candidate log-probs must be real numbers (no bool/str/None)")
    lp = np.asarray([float(v) for v in values], dtype=np.float64)
    if np.any(np.isnan(lp)):
        raise EgoScoringError(f"{ego_id}: NaN candidate log-prob")
    if np.any(lp == np.inf):
        raise EgoScoringError(f"{ego_id}: +inf candidate log-prob")
    if np.any(lp > 0):
        raise EgoScoringError(f"{ego_id}: positive candidate log-prob (probability > 1)")
    if not np.any(np.isfinite(lp)):
        raise EgoScoringError(f"{ego_id}: every candidate log-prob is -inf (no finite candidate)")
    return lp


def candidate_report(items: Mapping[str, EgoItem], logprobs: Mapping[str, Sequence[float]],
                     native_iou: Mapping[str, float], cohort: Sequence[str], tol: float = 1e-6) -> dict:
    """Legal-answer candidate diagnostic on the original order only.

    Inputs are validated before any selection: finite nonnegative tol; nonempty cohort of unique
    string IDs present in items; logprobs and native_iou keyed by exactly the cohort; native IoU
    finite in [0, 1]; candidate vectors per _candidate_logprobs. Selection (maximal summed
    log-prob, exact ties -> smallest bitmask) and the mass check (sum <= 1 + tol) are unchanged."""
    if not _real(tol) or not np.isfinite(tol) or tol < 0:
        raise EgoScoringError(f"canonical-mass tolerance must be a finite nonnegative number, got {tol!r}")
    cohort = list(cohort)
    if not cohort:
        raise EgoScoringError("empty candidate cohort")
    if any(not isinstance(i, str) for i in cohort) or len(set(cohort)) != len(cohort):
        raise EgoScoringError("candidate cohort IDs must be unique strings")
    missing_items = [i for i in cohort if i not in items]
    if missing_items:
        raise EgoScoringError(f"cohort IDs without items: {missing_items[:5]}")
    for name, mapping in (("logprobs", logprobs), ("native_iou", native_iou)):
        if set(mapping) != set(cohort):
            raise EgoScoringError(f"{name} keys must equal the cohort exactly "
                                  f"(missing {sorted(set(cohort) - set(mapping))[:5]}, "
                                  f"extra {sorted(set(mapping) - set(cohort))[:5]})")
    for i in cohort:
        v = native_iou[i]
        if not _real(v) or not np.isfinite(v) or not 0.0 <= float(v) <= 1.0:
            raise EgoScoringError(f"{i}: native IoU must be a finite number in [0, 1], got {v!r}")
    vectors = {i: _candidate_logprobs(i, logprobs[i]) for i in cohort}

    ious, disagreements, masses = [], [], {}
    for i in cohort:
        lp = vectors[i]
        m = float(lp.max())  # finite: at least one finite entry, none above 0
        log_mass = m + float(np.log(np.exp(lp - m).sum()))
        if not np.isfinite(log_mass) or np.exp(log_mass) > 1 + tol:
            raise EgoScoringError(f"{i}: canonical completion mass {np.exp(log_mass)} exceeds 1+tol")
        masses[i] = log_mass
        sel = select_candidate(lp.tolist())
        s = set_scores(True, candidate_set(sel), items[i].sensible_idx)["iou"]
        ious.append(s)
        if s != native_iou[i]:
            disagreements.append(i)
    return {"candidate_iou": float(np.mean(ious)), "native_iou_same_cohort": float(np.mean([native_iou[i] for i in cohort])),
            "iou_disagreements": disagreements, "log_mass": masses}
