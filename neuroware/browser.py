"""Decline-aware storage verdict for one local GGUF against a recorded Stage 0 bench.

Phase 1 scope:
  * one model, one ``summary.json`` from the storage micro-benchmark;
  * consume that schema (GB/s, implied tok/s, breakeven batch, fingerprint);
  * emit a table or ``--json`` verdict;
  * no Hugging Face fetch, no model index, no filters, no bench execution.

The storage tier is reported as theoretical unless a real batched path is
measured. Resident/host remains the only measured option by default. The
planner never promises streamed inference: a bandwidth number is not a
measured batched path, and this tool says so.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any

SCHEMA = "neuroware.browser/1"
STORAGE_SCHEMA = "nw-storage-stage0-final/1"


def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("storage bench root is not a JSON object")
    return data


def load_storage_bench(path: str) -> dict[str, Any]:
    """Load and minimally validate a Stage 0 final summary."""
    data = _load_json(path)
    data["_source_path"] = os.path.abspath(path)
    if data.get("schema") != STORAGE_SCHEMA:
        raise ValueError(
            f"expected schema {STORAGE_SCHEMA!r}, got {data.get('schema')!r}"
        )
    if not isinstance(data.get("model"), dict):
        raise ValueError("storage bench has no model record")
    if not isinstance(data.get("baseline"), dict):
        raise ValueError("storage bench has no baseline record")
    if not data.get("overall_best_cold_real") and not data.get("per_drive"):
        raise ValueError("storage bench has no cold real-data result")
    return data


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bench_hashes(bench: dict[str, Any]) -> set[str]:
    fmodel = (bench.get("fingerprint") or {}).get("model") or {}
    return {
        h for h in (
            fmodel.get("sha256_source"),
            fmodel.get("sha256_optane_copy"),
        ) if h
    }


def _model_matches(
    model: dict[str, Any],
    bench: dict[str, Any],
    *,
    verify: bool = False,
) -> tuple[bool, str]:
    """Does this model file correspond to the model the bench measured?"""
    bmodel = bench.get("model") or {}
    if not bmodel:
        return False, "storage bench has no model record"
    if not model.get("path"):
        return False, "model metadata has no path"

    same_path = os.path.realpath(model["path"]) == os.path.realpath(bmodel.get("path", ""))
    size_match = int(model.get("file_size") or 0) == int(bmodel.get("file_size") or 0)
    count_match = int(model.get("tensor_count") or 0) == int(bmodel.get("tensor_count") or 0)

    if same_path:
        if verify:
            hashes = _bench_hashes(bench)
            if not hashes:
                return True, "path matches; bench fingerprint has no SHA-256 to compare"
            actual = sha256_file(model["path"])
            if actual in hashes:
                return True, "path matches and SHA-256 matches the bench fingerprint"
            return False, "path matches but SHA-256 differs from the bench fingerprint"
        return True, "path matches the storage bench model"
    if not (size_match and count_match):
        return False, (
            "model size/tensor count differ from the bench "
            f"({model.get('file_size')}/{model.get('tensor_count')} vs "
            f"{bmodel.get('file_size')}/{bmodel.get('tensor_count')})"
        )
    if verify:
        hashes = _bench_hashes(bench)
        if not hashes:
            return True, "size/tensor count match; bench fingerprint has no SHA-256"
        actual = sha256_file(model["path"])
        if actual in hashes:
            return True, "size/tensor count match and SHA-256 matches the bench fingerprint"
        return False, "size/tensor count match but SHA-256 differs from the bench fingerprint"
    return True, (
        "size/tensor count match (path differs); pass --verify-model for SHA-256"
    )


def _best_cold_real(storage: dict[str, Any]) -> dict[str, Any]:
    best = storage.get("overall_best_cold_real") or {}
    if isinstance(best, dict) and best.get("logical_BPS"):
        return best
    best_drive: tuple[str, float, dict[str, Any]] | None = None
    for drive, value in (storage.get("per_drive") or {}).items():
        if not isinstance(value, dict):
            continue
        bw = value.get("best_logical_BPS")
        if bw and (best_drive is None or float(bw) > best_drive[1]):
            best_drive = (str(drive), float(bw), value)
    if best_drive is None:
        return {}
    drive, bw, value = best_drive
    return {
        "drive": drive,
        "mode": value.get("best_mode"),
        "jobs": value.get("best_jobs"),
        "rep": value.get("best_rep"),
        "logical_BPS": bw,
        "implied_tok_s_batch1": value.get("implied_tok_s_batch1"),
    }


def _brief_best(storage: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = storage.get(key)
    return value if isinstance(value, dict) and value else None


def evaluate_model(
    model: dict[str, Any],
    storage: dict[str, Any],
    *,
    ctx: int = 4096,
    cache_type: str = "f16",
    verify_model: bool = False,
    resident_host_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a decline-aware verdict for one model against one storage bench.

    Pure: no I/O, no probe, no plan execution. The caller supplies the model
    metadata, the loaded bench, and optionally the existing pipeline's plan.
    """
    matched, match_reason = _model_matches(model, storage, verify=verify_model)
    bmodel = storage.get("model") or {}
    baseline = storage.get("baseline") or {}
    baseline_tok = float(baseline.get("tok_s") or 0.0)
    baseline_batch = int(baseline.get("batch") or 1)
    margin = float((storage.get("preregistered") or {}).get("margin", 1.2))
    best = _best_cold_real(storage)
    best_bw = float(best.get("logical_BPS") or 0.0)
    tensor_bytes = int(bmodel.get("tensor_bytes") or 0) if matched else 0

    warnings: list[str] = []
    rationale: list[str] = []

    if not matched:
        warnings.append(
            "the storage bench is for a different model; its baseline and "
            "bandwidth are not applied to this file"
        )
        rationale.append(match_reason)
    elif not verify_model and os.path.realpath(model.get("path", "")) != os.path.realpath(
        bmodel.get("path", "")
    ):
        warnings.append(
            "model path differs from the bench path; size/tensor count match. "
            "Use --verify-model for SHA-256."
        )

    if not baseline_tok or baseline_batch <= 0:
        warnings.append("storage bench has no usable baseline tok/s/batch")

    required_bw_baseline = (
        tensor_bytes * baseline_tok / baseline_batch
        if tensor_bytes and baseline_tok and baseline_batch > 0
        else None
    )
    required_bw_batch1 = (
        tensor_bytes * baseline_tok
        if tensor_bytes and baseline_tok
        else None
    )
    required_bw_margin = (
        required_bw_batch1 * margin if required_bw_batch1 is not None else None
    )
    storage_tok_batch1 = (
        best_bw / tensor_bytes if best_bw and tensor_bytes else None
    )
    breakeven_batch = (
        baseline_tok * tensor_bytes / best_bw
        if best_bw and tensor_bytes and baseline_tok
        else None
    )
    breakeven_integer = (
        max(1, math.ceil(breakeven_batch - 1e-9))
        if breakeven_batch is not None
        else None
    )

    measured_batched = storage.get("measured_batched_path")
    if not isinstance(measured_batched, dict) or not matched:
        # A batched path measured for the bench model is not evidence about
        # this model, even if the file sizes happen to coincide.
        measured_batched = None

    if not matched:
        code = "model_mismatch"
        label = "NO MEASURED BASELINE FOR THIS MODEL"
        storage_status = "not_applied"
        measured_option = "resident/host"
        reason = (
            "The recorded bench is for a different model, so its baseline and "
            "bandwidth are not applied. Resident/host remains the only measured "
            "option; run Stage 0 for this model before drawing a storage conclusion."
        )
    elif not best_bw or not tensor_bytes:
        code = "no_storage_measurement"
        label = "NO STORAGE MEASUREMENT"
        storage_status = "no_measurement"
        measured_option = "resident/host"
        reason = (
            "The bench has no usable cold real-data result for this model. "
            "Resident/host remains the only measured option."
        )
    elif not baseline_tok or baseline_batch <= 0:
        code = "no_measured_baseline"
        label = "NO MEASURED BASELINE"
        storage_status = "theoretical_not_proven"
        measured_option = "resident/host"
        reason = (
            "There is a cold storage measurement but no usable baseline tok/s/batch, "
            "so the storage path cannot be judged. Resident/host remains the only "
            "measured option."
        )
    elif best_bw < required_bw_batch1:  # type: ignore[operator]
        code = "not_viable_batch1"
        label = "NOT VIABLE AT BATCH 1"
        storage_status = "theoretical_not_proven"
        measured_option = "resident/host"
        reason = (
            f"Cold storage read {best_bw / 1e9:.3f} GB/s yields "
            f"{storage_tok_batch1:.2f} tok/s at batch 1, below the locked "
            f"{baseline_tok:.1f} tok/s baseline (required "
            f"{required_bw_batch1 / 1e9:.3f} GB/s at batch 1"
            + (
                f"; the baseline batch {baseline_batch} needs "
                f"{required_bw_baseline / 1e9:.3f} GB/s"
                if baseline_batch != 1 and required_bw_baseline is not None
                else ""
            )
            + "). Linear batching would clear the bar at "
            f"batch {breakeven_batch:.2f} (integer {breakeven_integer}), but no real "
            "batched path has been measured. Resident/host remains the only measured "
            "option; the storage tier is theoretical and not a promise."
        )
    else:
        code = "theoretical_only"
        label = "THEORETICAL ONLY — NOT MEASURED"
        storage_status = "theoretical_not_proven"
        measured_option = "resident/host"
        reason = (
            f"Cold storage read {best_bw / 1e9:.3f} GB/s yields "
            f"{storage_tok_batch1:.2f} tok/s at batch 1, at or above the locked "
            f"{baseline_tok:.1f} tok/s baseline, but no real batched path has been "
            "measured. This is a theoretical clearing point, not a measured batched "
            "result. Resident/host remains the only measured option."
        )

    if measured_batched:
        m_tok = float(measured_batched.get("tok_s") or 0.0)
        m_batch = int(measured_batched.get("batch") or 1)
        if baseline_tok and m_tok >= baseline_tok:
            code = "measured_viable"
            label = "MEASURED VIABLE (BATCHED PATH)"
            storage_status = "measured_batched"
            measured_option = "storage (measured batched)"
            reason = (
                f"A real batched storage path measured {m_tok:.2f} tok/s at batch "
                f"{m_batch}, at or above the locked {baseline_tok:.1f} tok/s baseline. "
                "That is a measured batched result, not a bandwidth estimate."
            )
        else:
            warnings.append(
                f"a measured batched path exists but measured {m_tok:.2f} tok/s at "
                f"batch {m_batch}, below the {baseline_tok:.1f} tok/s baseline"
            )

    if measured_batched is None:
        rationale.append(
            "No real batched path is recorded in this bench; a storage number alone "
            "is not a measured batched result."
        )

    if best:
        rationale.append(
            f"Best cold read: {best.get('drive')}/{best.get('mode')} jobs="
            f"{best.get('jobs')} rep={best.get('rep')} at "
            f"{best_bw / 1e9:.3f} GB/s logical "
            f"({float(best.get('device_BPS') or 0) / 1e9:.3f} GB/s device)."
        )
    if required_bw_batch1 is not None:
        if baseline_batch == 1:
            rationale.append(
                f"Required for the locked {baseline_tok:.1f} tok/s baseline at "
                f"batch 1: {required_bw_batch1 / 1e9:.3f} GB/s"
                + (
                    f" (pre-registered 1.2x margin: "
                    f"{required_bw_margin / 1e9:.3f} GB/s)"
                    if required_bw_margin is not None else ""
                )
                + "."
            )
        else:
            rationale.append(
                f"Required for the locked {baseline_tok:.1f} tok/s baseline at "
                f"batch {baseline_batch}: "
                f"{required_bw_baseline / 1e9:.3f} GB/s; the batch-1 requirement "
                f"to match that tok/s is {required_bw_batch1 / 1e9:.3f} GB/s"
                + (
                    f" (pre-registered 1.2x margin: "
                    f"{required_bw_margin / 1e9:.3f} GB/s)"
                    if required_bw_margin is not None else ""
                )
                + "."
            )
    if breakeven_batch is not None:
        rationale.append(
            f"Theoretical breakeven under linear batching: batch "
            f"{breakeven_batch:.2f} (integer {breakeven_integer})."
        )
    if resident_host_plan is not None:
        placement = resident_host_plan.get("placement") or {}
        predicted = placement.get("predicted") or {}
        rationale.append(
            "Resident/host plan: "
            f"{resident_host_plan.get('backend')} backend, "
            f"{resident_host_plan.get('layers_on_gpu')}/"
            f"{resident_host_plan.get('layers_total')} layers on device, "
            f"placement limit {placement.get('bottleneck')}."
        )
        if predicted.get("planned") is not None:
            rationale.append(
                f"Plan estimate: {predicted['planned']} tok/s (upper bound, not a "
                "measurement; it ignores dequantisation and compute)."
            )
        else:
            rationale.append(
                "Plan estimate: unavailable because tier bandwidth was not measured; "
                "this is not a measured tok/s."
            )

    if resident_host_plan is not None:
        plan_predicted = (resident_host_plan.get("placement") or {}).get("predicted") or {}
        plan_est = plan_predicted.get("planned")
    else:
        plan_est = None

    if storage.get("stage1_proceed") is False:
        rationale.append(
            "Stage 1 was not run (stage1_proceed=false); no batched decode "
            "measurement exists."
        )

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "scope": "phase-1 single-model decline-aware storage verdict",
        "runtime": {"ctx": ctx, "cache_type": cache_type},
        "model": {
            "path": model.get("path"),
            "name": model.get("name"),
            "architecture": model.get("architecture"),
            "file_type": model.get("file_type"),
            "bits_per_weight": model.get("bits_per_weight"),
            "file_size": model.get("file_size"),
            "file_size_gb": model.get("file_size_gb"),
            "layers": model.get("layers"),
            "tensor_count": model.get("tensor_count"),
            "context_length": model.get("context_length"),
            "head_count": model.get("head_count"),
            "head_count_kv": model.get("head_count_kv"),
            "matches_storage_bench": matched,
            "match_reason": match_reason,
            "tensor_bytes_used": tensor_bytes or None,
        },
        "storage_bench": {
            "path": storage.get("_source_path"),
            "schema": storage.get("schema"),
            "model_path": bmodel.get("path"),
            "model_file_size": bmodel.get("file_size"),
            "model_tensor_bytes": bmodel.get("tensor_bytes"),
            "model_tensor_count": bmodel.get("tensor_count"),
            "fingerprint": storage.get("fingerprint"),
            "fingerprint_file": storage.get("fingerprint_file"),
        },
        "baseline": {
            "tok_s": baseline_tok or None,
            "batch": baseline_batch or None,
            "description": baseline.get("description"),
        },
        "storage": {
            "best_cold_real": {
                key: best.get(key)
                for key in (
                    "run_id", "drive", "mode", "jobs", "rep", "logical_BPS",
                    "device_BPS", "latency_p50_us", "latency_p95_us",
                    "burst_BPS", "sustained_BPS", "implied_tok_s_batch1",
                )
                if key in best
            },
            "best_by_drive": storage.get("per_drive") or {},
            "seq_ceiling": _brief_best(storage, "best_cold_seq_ceiling"),
            "warm_page_cache": _brief_best(storage, "best_warm_real_page_cache"),
            "required_bw_for_baseline_gbs": (
                round(required_bw_baseline / 1e9, 6)
                if required_bw_baseline is not None else None
            ),
            "required_bw_for_batch1_gbs": (
                round(required_bw_batch1 / 1e9, 6)
                if required_bw_batch1 is not None else None
            ),
            "required_bw_for_margin_gbs": (
                round(required_bw_margin / 1e9, 6)
                if required_bw_margin is not None else None
            ),
            "theoretical_tok_s_batch1": (
                round(storage_tok_batch1, 6) if storage_tok_batch1 is not None else None
            ),
            "margin_vs_baseline": (
                round(storage_tok_batch1 / baseline_tok, 6)
                if storage_tok_batch1 is not None and baseline_tok
                else None
            ),
            "breakeven_batch": (
                round(breakeven_batch, 6) if breakeven_batch is not None else None
            ),
            "breakeven_batch_integer": breakeven_integer,
            "preregistered_margin": margin,
            "preregistered_pass": (
                bool(
                    storage_tok_batch1 is not None
                    and baseline_tok
                    and storage_tok_batch1 >= baseline_tok * margin
                )
                if storage_tok_batch1 is not None and baseline_tok
                else False
            ),
            "real_batched_path_measured": measured_batched is not None,
            "breakeven_table": storage.get("breakeven_table") or [],
            "stage1_proceed": storage.get("stage1_proceed"),
        },
        "resident_host": {
            "plan": resident_host_plan,
            "plan_estimated_tok_s": plan_est,
            "plan_note": (
                "plan estimate is an upper bound and is not a measurement; "
                "it may be unavailable when tier bandwidth was not measured"
                if plan_est is not None
                else "no plan estimate available; this is not a measurement"
            ),
            "measured_tok_s": (
                baseline_tok if matched and baseline_tok else None
            ),
            "measured_source": (
                baseline.get("description")
                if matched and baseline_tok
                else None
            ),
        },
        "verdict": {
            "code": code,
            "label": label,
            "storage_status": storage_status,
            "measured_option": measured_option,
            "reason": reason,
            "breakeven_batch": (
                round(breakeven_batch, 6) if breakeven_batch is not None else None
            ),
            "breakeven_batch_integer": breakeven_integer,
            "linear_scaling_assumption": True,
            "real_batched_path_measured": measured_batched is not None,
        },
        "rationale": rationale,
        "warnings": warnings,
    }
    return report


def format_browser(report: dict[str, Any]) -> str:
    model = report["model"]
    storage = report["storage"]
    verdict = report["verdict"]
    baseline = report["baseline"]
    resident = report["resident_host"]

    def gb(value: Any, digits: int = 3) -> str:
        return "n/a" if value is None else f"{float(value) / 1e9:.{digits}f} GB/s"

    def tok(value: Any, digits: int = 2) -> str:
        return "n/a" if value is None else f"{float(value):.{digits}f} tok/s"

    lines = [
        "NeuroWare browser — storage verdict (phase 1, decline-aware)",
        f"  model       : {model.get('name') or 'unknown'} "
        f"({model.get('architecture') or '?'}) "
        f"{model.get('file_type') or '?'}, {model.get('layers') or '?'} layers, "
        f"{model.get('tensor_count') or '?'} tensors, "
        f"{model.get('file_size_gb') or '?'} GiB file / "
        f"{(model.get('tensor_bytes_used') or 0) / 1024**2:.2f} MiB tensors",
        f"  bench match : {'yes' if model.get('matches_storage_bench') else 'NO'} "
        f"— {model.get('match_reason')}",
        f"  fingerprint : {report.get('storage_bench', {}).get('fingerprint_file') or 'inline in summary'}",
        f"  context     : {report.get('runtime', {}).get('ctx', 'n/a')} "
        f"(KV/cache type {report.get('runtime', {}).get('cache_type', 'n/a')})",
        f"  resident/host plan: "
        f"{_plan_backend(resident.get('plan'))}, "
        f"{_plan_layers(resident.get('plan'))}, "
        f"placement limit {_plan_bottleneck(resident.get('plan'))}",
        f"  measured best path: "
        f"{tok(baseline.get('tok_s')) if baseline.get('tok_s') else 'n/a'} "
        f"@ batch {baseline.get('batch') or '?'} — "
        f"{baseline.get('description') or 'no baseline description'}",
        f"  storage best: "
        f"{storage.get('best_cold_real', {}).get('drive')}/"
        f"{storage.get('best_cold_real', {}).get('mode')} "
        f"jobs={storage.get('best_cold_real', {}).get('jobs')} "
        f"rep={storage.get('best_cold_real', {}).get('rep')} "
        f"— {gb(storage.get('best_cold_real', {}).get('logical_BPS'))} logical, "
        f"{tok(storage.get('theoretical_tok_s_batch1'))} theoretical @ batch 1",
        _required_line(report),
        f"  breakeven   : batch "
        f"{storage.get('breakeven_batch') if storage.get('breakeven_batch') is not None else 'n/a'} "
        f"(integer {storage.get('breakeven_batch_integer') or 'n/a'}) "
        f"under linear batching — theoretical, not measured",
        f"  verdict     : {verdict.get('label')}",
        f"  reason      : {verdict.get('reason')}",
        f"  storage     : {verdict.get('storage_status')}; "
        f"real batched path measured: "
        f"{'yes' if verdict.get('real_batched_path_measured') else 'no'}",
        f"  measured    : {verdict.get('measured_option')}"
        + (" only" if verdict.get("measured_option") == "resident/host" else ""),
        f"  note        : a storage bandwidth number is not a measured batched "
        f"path; no storage-mediated inference is promised.",
    ]
    if report.get("warnings"):
        lines.append("")
        lines.append("  warnings:")
        for warning in report["warnings"]:
            lines.append(f"    - {warning}")
    if report.get("rationale"):
        lines.append("")
        lines.append("  why:")
        for item in report["rationale"]:
            lines.append(f"    - {item}")
    return "\n".join(lines)


def _gbs(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f} GB/s"


def _required_line(report: dict[str, Any]) -> str:
    storage = report["storage"]
    baseline = report["baseline"]
    batch = int(baseline.get("batch") or 1)
    margin = storage.get("preregistered_margin") or 1.2
    base = _gbs(storage.get("required_bw_for_baseline_gbs"))
    batch1 = _gbs(storage.get("required_bw_for_batch1_gbs"))
    margin_bw = _gbs(storage.get("required_bw_for_margin_gbs"))
    if batch == 1:
        return f"  required    : batch 1: {batch1} ({margin_bw} at {margin}x)"
    return (
        f"  required    : batch {batch}: {base}; batch 1: {batch1} "
        f"({margin_bw} at {margin}x)"
    )


def _plan_backend(plan: dict[str, Any] | None) -> str:
    return str((plan or {}).get("backend") or "n/a")


def _plan_layers(plan: dict[str, Any] | None) -> str:
    if not plan:
        return "n/a"
    return f"{plan.get('layers_on_gpu')}/{plan.get('layers_total')} on device"


def _plan_bottleneck(plan: dict[str, Any] | None) -> str:
    if not plan:
        return "n/a"
    return str((plan.get("placement") or {}).get("bottleneck") or "n/a")