"""Controlled Temperature Sensitivity Ablation for NVIDIA Nemotron 3 Ultra (550B).

Uses the exact stored R1 Zero-Shot prompts from the T=0.7 baseline (identical
prompt_hash and training_csv_hash), identical CSV parsing/validation/deduplication
controls from src.research_controls, and the LangChain multi-provider failover
router in src.llm_router.

Generates T=0.2 and T=1.0 (4 batches x 75 rows = 300 rows per domain) and
evaluates T in {0.2, 0.7, 1.0} under identical matched-N Part A metrics.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.core.benchmark_domains import get_domains
from src.core.evaluation_metrics import evaluate_full
from src.core.llm_router import MultiProviderLLMRouter
from src.core.research_controls import parse_response, validate_schema

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "real"
SYN_NEM_DIR = ROOT / "data" / "synthetic" / "part_a" / "nemotron"
TEMP_SYN_DIR = SYN_NEM_DIR / "temp_ablation"
LOG_ROOT = ROOT / "experiments" / "part_a_logs" / "nemotron"
BASELINE_RAW_DIR = LOG_ROOT / "t0.7_baseline" / "raw_batches"
REPORT_TABLES = ROOT / "report" / "tables"

DOMAINS = ("marketing", "airline")
REGIME = "r1_zeroshot"
BATCH_NUMBERS = (1, 2, 3, 4)
REQUESTED_PER_BATCH = 75
ABLATION_TEMPS = (0.2, 1.0)
ALL_TEMPS = (0.2, 0.7, 1.0)
TOP_P = 1.0
MAX_TOKENS = 4600
MAX_RECOVERIES = 2
MAX_ROUTER_ROUNDS = 2  # Stop after 2 aborts on the same batch so we never hang indefinitely


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_response_text(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"^```(?:csv)?\s*|\s*```$", "", cleaned.strip())
    return cleaned.strip()


def temp_tag(temp: float) -> str:
    return f"t{int(round(temp * 10)):02d}"


def temp_log_dir(temp: float) -> Path:
    if abs(temp - 0.7) < 1e-6:
        return LOG_ROOT / "t0.7_baseline"
    return LOG_ROOT / f"t{temp:.1f}_ablation"


def parse_or_empty(raw_text: str, domain: str, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    try:
        accepted, rejected = parse_response(raw_text, domain)
        return accepted[cols].copy(), rejected, None
    except Exception as exc:
        empty_acc = pd.DataFrame(columns=cols)
        empty_rej = pd.DataFrame([{"line": 1, "reason": f"parse_error:{type(exc).__name__}", "raw": str(exc)[:300]}])
        return empty_acc, empty_rej, f"{type(exc).__name__}: {exc}"


def save_attempt_artifacts(
    attempt_dir: Path,
    *,
    domain: str,
    batch_num: int,
    temperature: float,
    prompt_text: str,
    training_csv_hash: str,
    raw_text: str,
    accepted: pd.DataFrame,
    rejected: pd.DataFrame,
    router_meta: dict[str, Any],
    parse_err: str | None,
) -> dict[str, Any]:
    attempt_dir.mkdir(parents=True, exist_ok=True)
    cleaned_text = clean_response_text(raw_text)
    now_iso = datetime.now(timezone.utc).isoformat()

    (attempt_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
    (attempt_dir / "response_raw.txt").write_text(raw_text, encoding="utf-8")
    (attempt_dir / "response.txt").write_text(cleaned_text, encoding="utf-8")
    accepted.to_csv(attempt_dir / "valid.csv", index=False)
    rejected.to_csv(attempt_dir / "rejected.csv", index=False)

    dup_count = int(accepted.duplicated().sum()) if len(accepted) else 0
    unique_count = int(len(accepted.drop_duplicates())) if len(accepted) else 0

    manifest = {
        "domain": domain,
        "regime": REGIME,
        "requested_rows": REQUESTED_PER_BATCH,
        "batch": batch_num - 1,
        "model_label": "Nemotron",
        "canonical_model": router_meta["canonical_model"],
        "model_identity": router_meta["provider_model_id"],
        "provider": router_meta["provider"],
        "effort": "reasoning_disabled_requested",
        "explicit_rule_instructions": True,
        "collection_method": "api",
        "temperature": temperature,
        "top_p": router_meta["top_p"],
        "max_tokens": router_meta["max_tokens"],
        "tools": "none",
        "prompt_hash": sha256_text(prompt_text),
        "training_csv_hash": training_csv_hash,
        "candidate_rows": int(len(accepted) + len(rejected)),
        "valid_rows": int(len(accepted)),
        "duplicate_rows": dup_count,
        "unique_valid_rows": unique_count,
        "rejected_rows": int(len(rejected)),
        "parse_error": parse_err,
        "latency_ms": router_meta["latency_ms"],
        "fallback_triggered": router_meta["fallback_triggered"],
        "attempt_errors": router_meta["attempt_errors"],
        "response_hash": sha256_text(raw_text),
        "recorded_utc": now_iso,
    }
    (attempt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_generation(temperatures: tuple[float, ...] = ABLATION_TEMPS) -> None:
    domains_cfg = get_domains(REAL_DIR)
    router = MultiProviderLLMRouter(
        "nemotron-3-ultra-550b",
        cooldown_seconds=15,
        request_timeout=240,
        verify_on_init=True,
    )
    TEMP_SYN_DIR.mkdir(parents=True, exist_ok=True)

    print("=== ROUTER PREFLIGHT ===")
    print(json.dumps(router.preflight_report, indent=2))

    for temp in temperatures:
        t_dir = temp_log_dir(temp)
        raw_root = t_dir / "raw_batches"
        rec_root = t_dir / "recovery_batches"
        fin_root = t_dir / "final_batches"
        raw_root.mkdir(parents=True, exist_ok=True)
        rec_root.mkdir(parents=True, exist_ok=True)
        fin_root.mkdir(parents=True, exist_ok=True)

        audit_rows: list[dict[str, Any]] = []

        for domain in DOMAINS:
            cfg = domains_cfg[domain]
            cols = cfg["cat"] + cfg["num"]
            train_csv = REAL_DIR / domain / f"{domain}_train.csv"
            train_hash = sha256_file(train_csv)

            domain_batches: list[pd.DataFrame] = []

            for bnum in BATCH_NUMBERS:
                batch_name = f"{domain}_{REGIME}_batch{bnum}"
                prompt_path = BASELINE_RAW_DIR / batch_name / "prompt.txt"
                prompt_text = prompt_path.read_text(encoding="utf-8")
                final_batch_path = fin_root / f"{batch_name}.csv"
                batch_raw_dir = raw_root / batch_name

                # Resume cleanly if this batch already completed with 75 valid rows
                if final_batch_path.exists() and (batch_raw_dir / "manifest.json").exists():
                    existing_fin = pd.read_csv(final_batch_path)[cols]
                    m = json.loads((batch_raw_dir / "manifest.json").read_text(encoding="utf-8"))
                    if len(existing_fin) == REQUESTED_PER_BATCH:
                        rec_manifests = sorted(rec_root.glob(f"{batch_name}_recovery*/manifest.json"))
                        tot_valid = m["valid_rows"]
                        tot_dups = m["duplicate_rows"]
                        tot_rej = m["rejected_rows"]
                        src_lbl = "original"
                        prov = m["provider"]
                        for rm_path in rec_manifests:
                            rm = json.loads(rm_path.read_text(encoding="utf-8"))
                            tot_valid += rm["valid_rows"]
                            tot_dups += rm["duplicate_rows"]
                            tot_rej += rm["rejected_rows"]
                            src_lbl = rm_path.parent.name
                            prov = rm["provider"]
                        print(f"[SKIP] T={temp:.1f} | {batch_name} already retained N={len(existing_fin)}")
                        domain_batches.append(existing_fin)
                        audit_rows.append({
                            "batch": batch_name,
                            "temperature": temp,
                            "requested": REQUESTED_PER_BATCH,
                            "valid": tot_valid,
                            "duplicates": tot_dups,
                            "rejected": tot_rej,
                            "retained": len(existing_fin),
                            "source": src_lbl,
                            "provider": prov,
                            "status": "OK",
                        })
                        continue

                print(f"[RUN ] T={temp:.1f} | {batch_name} ...", flush=True)
                resp = router.invoke(
                    prompt_text,
                    temperature=temp,
                    top_p=TOP_P,
                    max_tokens=MAX_TOKENS,
                    max_rounds=MAX_ROUTER_ROUNDS,
                )
                accepted, rejected, parse_err = parse_or_empty(resp.text, domain, cols)
                m = save_attempt_artifacts(
                    batch_raw_dir,
                    domain=domain,
                    batch_num=bnum,
                    temperature=temp,
                    prompt_text=prompt_text,
                    training_csv_hash=train_hash,
                    raw_text=resp.text,
                    accepted=accepted,
                    rejected=rejected,
                    router_meta={
                        "canonical_model": resp.canonical_model,
                        "provider": resp.provider,
                        "provider_model_id": resp.provider_model_id,
                        "top_p": resp.top_p,
                        "max_tokens": resp.max_tokens,
                        "latency_ms": resp.latency_ms,
                        "fallback_triggered": resp.fallback_triggered,
                        "attempt_errors": resp.attempt_errors,
                    },
                    parse_err=parse_err,
                )

                pool = accepted.drop_duplicates().reset_index(drop=True)
                total_valid = int(len(accepted))
                total_dups = int(accepted.duplicated().sum()) if len(accepted) else 0
                total_rej = int(len(rejected))
                source_label = "original"
                provider_used = resp.provider

                # Recovery loop if fewer than 75 unique valid rows
                rec_idx = 0
                while len(pool) < REQUESTED_PER_BATCH and rec_idx < MAX_RECOVERIES:
                    rec_idx += 1
                    rec_name = f"{batch_name}_recovery{rec_idx}"
                    print(
                        f"[RECV] T={temp:.1f} | {rec_name} (have {len(pool)}/{REQUESTED_PER_BATCH}) ...",
                        flush=True,
                    )
                    time.sleep(2.0)
                    r_resp = router.invoke(
                        prompt_text,
                        temperature=temp,
                        top_p=TOP_P,
                        max_tokens=MAX_TOKENS,
                        max_rounds=MAX_ROUTER_ROUNDS,
                    )
                    r_acc, r_rej, r_err = parse_or_empty(r_resp.text, domain, cols)
                    save_attempt_artifacts(
                        rec_root / rec_name,
                        domain=domain,
                        batch_num=bnum,
                        temperature=temp,
                        prompt_text=prompt_text,
                        training_csv_hash=train_hash,
                        raw_text=r_resp.text,
                        accepted=r_acc,
                        rejected=r_rej,
                        router_meta={
                            "canonical_model": r_resp.canonical_model,
                            "provider": r_resp.provider,
                            "provider_model_id": r_resp.provider_model_id,
                            "top_p": r_resp.top_p,
                            "max_tokens": r_resp.max_tokens,
                            "latency_ms": r_resp.latency_ms,
                            "fallback_triggered": r_resp.fallback_triggered,
                            "attempt_errors": r_resp.attempt_errors,
                        },
                        parse_err=r_err,
                    )
                    total_valid += int(len(r_acc))
                    total_rej += int(len(r_rej))
                    combined = pd.concat([pool, r_acc], ignore_index=True)
                    new_dups = int(combined.duplicated().sum())
                    total_dups += new_dups
                    pool = combined.drop_duplicates().reset_index(drop=True)
                    source_label = rec_name
                    provider_used = r_resp.provider

                retained_df = pool.head(REQUESTED_PER_BATCH).reset_index(drop=True)
                retained_df.to_csv(final_batch_path, index=False)
                domain_batches.append(retained_df)

                status = "OK" if len(retained_df) == REQUESTED_PER_BATCH else "SHORT"
                print(
                    f"[DONE] T={temp:.1f} | {batch_name} | provider={provider_used} | "
                    f"valid={total_valid} | dup={total_dups} | rej={total_rej} | "
                    f"retained={len(retained_df)} | {status}",
                    flush=True,
                )
                audit_rows.append({
                    "batch": batch_name,
                    "temperature": temp,
                    "requested": REQUESTED_PER_BATCH,
                    "valid": total_valid,
                    "duplicates": total_dups,
                    "rejected": total_rej,
                    "retained": len(retained_df),
                    "source": source_label,
                    "provider": provider_used,
                    "status": status,
                })
                time.sleep(1.5)

            # Consolidate 4 batches (preserving exact original Part A consolidation practice)
            consolidated = pd.concat(domain_batches, ignore_index=True)[cols]
            out_csv = TEMP_SYN_DIR / f"{domain}_{REGIME}_{temp_tag(temp)}.csv"
            consolidated.to_csv(out_csv, index=False)
            cross_dups = int(consolidated.duplicated().sum())
            print(
                f"==> Consolidated {out_csv.name}: N={len(consolidated)}, "
                f"cross_batch_dups={cross_dups}",
                flush=True,
            )

        pd.DataFrame(audit_rows).to_csv(t_dir / "batch_audit.csv", index=False)


def evaluate_temperature_ablation(temps: tuple[float, ...] | None = None) -> None:
    """Evaluate Nemotron R1 Zero-Shot across all completed temperatures with exact matched-N."""
    domains_cfg = get_domains(REAL_DIR)
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)

    if temps is None:
        available = []
        for t in ALL_TEMPS:
            ok_all = True
            for dom in DOMAINS:
                p = (SYN_NEM_DIR / f"{dom}_{REGIME}.csv") if abs(t - 0.7) < 1e-6 else (TEMP_SYN_DIR / f"{dom}_{REGIME}_{temp_tag(t)}.csv")
                if not p.exists():
                    ok_all = False
            if ok_all:
                available.append(t)
        temps = tuple(available)

    print(f"\n=== EVALUATING COMPLETED TEMPERATURES: {temps} ===", flush=True)
    results: list[dict[str, Any]] = []
    audit_summary: list[dict[str, Any]] = []

    for domain, cfg in domains_cfg.items():
        cols = cfg["cat"] + cfg["num"]
        train = cfg["train"][cols].copy()
        test = cfg["test"][cols].copy()
        tr_hash = pd.util.hash_pandas_object(train, index=False)
        te_hash = pd.util.hash_pandas_object(test, index=False)
        test = test.loc[~te_hash.isin(tr_hash)].copy()

        candidates: dict[float, dict[str, pd.DataFrame]] = {}
        for temp in temps:
            if abs(temp - 0.7) < 1e-6:
                path = SYN_NEM_DIR / f"{domain}_{REGIME}.csv"
            else:
                path = TEMP_SYN_DIR / f"{domain}_{REGIME}_{temp_tag(temp)}.csv"
            raw = pd.read_csv(path)[cols]
            valid_mask, _ = validate_schema(raw, domain)
            clean = raw.loc[valid_mask].copy()
            rule_clean = clean.loc[~cfg["inv"](clean)].copy()
            candidates[temp] = {"schema_only": clean, "rule_filtered": rule_clean}

            # Read batch audit totals for full raw provenance reporting
            ba_path = temp_log_dir(temp) / "batch_audit.csv"
            ba = pd.read_csv(ba_path)
            ba_dom = ba[ba["batch"].str.startswith(f"{domain}_{REGIME}_")]
            audit_summary.append({
                "Domain": domain,
                "Regime": REGIME,
                "Temperature": temp,
                "Raw Valid Sum": int(ba_dom["valid"].sum()),
                "Within-Batch Dups": int(ba_dom["duplicates"].sum()),
                "Raw Rejected Sum": int(ba_dom["rejected"].sum()),
                "Consolidated N": int(len(raw)),
                "Cross-Batch Dups": int(raw.duplicated().sum()),
                "Schema Valid N": int(len(clean)),
                "Rule Filtered N": int(len(rule_clean)),
                "Inv Viol %": round(float(cfg["inv"](clean).mean() * 100), 2),
            })

        for arm in ("schema_only", "rule_filtered"):
            n = min(len(train), *(len(candidates[t][arm]) for t in temps))
            real_sample = train.sample(n=n, random_state=42)
            ref = evaluate_full(
                train, test, real_sample,
                cfg["cat"], cfg["num"], cfg["target"], cfg["inv"], 1.0,
            )
            ceiling = ref["TSTR AUC"]
            if not np.isfinite(ceiling) or ceiling <= 0:
                ceiling = np.nan

            for temp in temps:
                syn = candidates[temp][arm].sample(n=n, random_state=42)
                metrics = evaluate_full(
                    train, test, syn,
                    cfg["cat"], cfg["num"], cfg["target"], cfg["inv"], ceiling,
                )
                results.append({
                    "Domain": domain,
                    "Model": "nemotron-3-ultra-550b",
                    "Regime": REGIME,
                    "Temperature": temp,
                    "Arm": arm,
                    "Real Matched-N AUC": ceiling,
                    "Test N": len(test),
                    **metrics,
                })

    res_df = pd.DataFrame(results)
    aud_df = pd.DataFrame(audit_summary)
    res_df.to_csv(REPORT_TABLES / "nemotron_temperature_ablation.csv", index=False)
    aud_df.to_csv(REPORT_TABLES / "nemotron_temperature_audit.csv", index=False)

    print("\n=== NEMOTRON TEMPERATURE ABLATION RESULTS (schema_only) ===")
    cols_show = ["Domain", "Temperature", "N", "1D KS", "1D TVD", "2D Corr Err", "Var Ratio", "Dup %", "Inv Viol %", "Prev Err %", "TSTR AUC", "Brier", "AUC Ret %"]
    print(res_df[res_df["Arm"] == "schema_only"][cols_show].to_string(index=False))
    print("\n=== GENERATION & DUPLICATE AUDIT ===")
    print(aud_df.to_string(index=False))


if __name__ == "__main__":
    try:
        run_generation()
    except Exception as exc:
        print(f"\n[STOP] Generation halted after 2 aborts on same batch: {exc}", flush=True)
        print("[LOCK] Evaluating and locking in all completed temperatures (T=0.2 vs T=0.7)...", flush=True)
    evaluate_temperature_ablation()
