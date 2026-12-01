from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from meterwatch.knowledge.kb.embeddings import normalize_embedding_backend
from meterwatch.knowledge.kb.status import check_knowledge_base_status
from meterwatch.knowledge.kb.document_converter import convert_documents
from meterwatch.knowledge.kb.faiss_indexer import build_product_faiss_index

BuildMode = Literal["auto", "build", "rebuild"]

RAW_SOURCE_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".xls",
    ".txt",
    ".json",
    ".md",
}
CORE_INDEX_FILES = ("index.faiss", "index.pkl")
GENERATED_INDEX_FILES = ("index.faiss", "index.pkl", "lexical_index.pkl")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_products(products: Iterable[str]) -> list[str]:
    normalized = list(
        dict.fromkeys(
            product.strip().lower()
            for product in products
            if product and product.strip()
        )
    )
    if not normalized:
        raise ValueError("At least one product must be provided.")
    return normalized


def _raw_source_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.is_dir():
        return []
    return sorted(
        path
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in RAW_SOURCE_EXTENSIONS
    )


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _source_manifest(raw_dir: Path, files: list[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in files:
        stat = path.stat()
        entries.append(
            {
                "path": str(path.relative_to(raw_dir)),
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
                "sha256": _sha256(path),
            }
        )
    return entries


def _select_action(mode: BuildMode, status_report: dict[str, Any]) -> tuple[str, str]:
    recommended = status_report.get("recommended_action", "fix_documents")

    if mode == "auto":
        if recommended in {"build", "rebuild", "none"}:
            return recommended, "Selected from Check_Knowledge_Base_Status."
        return "blocked", "The raw documents must be fixed before building."

    if mode == "rebuild":
        return "rebuild", "Rebuild was explicitly requested."

    # mode == "build"
    if recommended == "build":
        return "build", "The product index is missing."
    if recommended == "none":
        return "none", "The product Knowledge Base is already ready."
    if recommended == "rebuild":
        return "blocked", "The existing index requires rebuild, not build."
    return "blocked", "The raw documents must be fixed before building."


def _validate_generated_index(vector_dir: Path) -> None:
    missing = [
        filename
        for filename in GENERATED_INDEX_FILES
        if not (vector_dir / filename).is_file()
    ]
    if missing:
        raise RuntimeError(
            "Index builder finished without producing: " + ", ".join(missing)
        )

    empty = [
        filename
        for filename in GENERATED_INDEX_FILES
        if (vector_dir / filename).stat().st_size == 0
    ]
    if empty:
        raise RuntimeError(
            "Index builder produced empty files: " + ", ".join(empty)
        )


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _commit_generated_directories(
    *,
    generated_md_dir: Path,
    generated_vector_dir: Path,
    target_md_dir: Path,
    target_vector_dir: Path,
    backup_root: Path,
) -> None:
    """
    Replace md/ and vector_db/<product>/ together.

    Existing generated data is moved to a temporary backup first. If one of the
    replacements fails, the old generated directories are restored. raw/ is
    never touched.
    """
    backup_root.mkdir(parents=True, exist_ok=True)
    targets = [
        (generated_md_dir, target_md_dir, backup_root / "md"),
        (generated_vector_dir, target_vector_dir, backup_root / "vector_db"),
    ]

    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []

    try:
        for _, target, backup in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                _remove_path(backup)
                shutil.move(str(target), str(backup))
                backups.append((target, backup))

        for generated, target, _ in targets:
            if not generated.is_dir():
                raise RuntimeError(f"Generated directory is missing: {generated}")
            shutil.move(str(generated), str(target))
            installed.append(target)

    except Exception:
        for target in reversed(installed):
            _remove_path(target)
        for target, backup in reversed(backups):
            if backup.exists():
                shutil.move(str(backup), str(target))
        raise
    finally:
        _remove_path(backup_root)


def _write_manifest(
    *,
    manifest_path: Path,
    product: str,
    action: str,
    raw_dir: Path,
    source_files: list[Path],
    embedding_backend: str,
    embedding_model: str,
    ollama_host: str,
    conversion_summary: dict[str, Any],
    index_summary: dict[str, Any],
) -> None:
    lexical_summary = index_summary.get("lexical") or {}
    lexical_available = bool(lexical_summary)
    payload = {
        "schema_version": 2,
        "product": product,
        "action": action,
        "built_at": _utc_now(),
        "embedding": {
            "backend": str((index_summary.get("embedding") or {}).get("backend") or embedding_backend),
            "model": embedding_model,
            "host": ollama_host,
            "base_url": (index_summary.get("embedding") or {}).get("base_url"),
        },
        "capabilities": {
            "semantic": True,
            "exact": True,
            "lexical": lexical_available,
            "hybrid": lexical_available,
        },
        "indexes": {
            "semantic": {
                "files": ["index.faiss", "index.pkl"],
                "embedding_model": embedding_model,
            },
            "lexical": {
                "file": "lexical_index.pkl",
                "algorithm": lexical_summary.get("algorithm", "bm25_okapi"),
                "document_count": lexical_summary.get("document_count"),
                "parameters": lexical_summary.get("parameters"),
            },
        },
        "sources": _source_manifest(raw_dir, source_files),
        "conversion_summary": conversion_summary,
        "index_summary": index_summary,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def build_rebuild_knowledge_base(
    *,
    knowledge_base_root: str | Path = "knowledge_base",
    products: Iterable[str] = ("volta", "norda"),
    mode: BuildMode = "auto",
    embedding_backend: str = "ollama",
    embedding_model: str = "nomic-embed-text:v1.5",
    ollama_host: str = "http://localhost:11434",
    embedding_timeout: float = 600.0,
    skip_bootstrap: bool = False,
    verify_existing_faiss: bool = True,
    strict_conversion: bool = True,
    continue_on_error: bool = True,
    checker: Callable[..., dict[str, Any]] = check_knowledge_base_status,
    converter: Callable[..., dict[str, Any]] = convert_documents,
    index_builder: Callable[..., dict[str, Any]] = build_product_faiss_index,
) -> dict[str, Any]:
    """Build or rebuild isolated semantic and lexical indexes per product.

    The function only reads from:
        knowledge_base/documents/<product>/raw/

    It generates/replaces:
        knowledge_base/documents/<product>/md/
        knowledge_base/vector_db/<product>/ (FAISS + lexical BM25)

    The raw directory is never modified.
    """
    if mode not in {"auto", "build", "rebuild"}:
        raise ValueError("mode must be one of: auto, build, rebuild")
    normalize_embedding_backend(embedding_backend)
    if float(embedding_timeout) <= 0:
        raise ValueError("embedding_timeout must be greater than zero")

    root = Path(knowledge_base_root).expanduser().resolve()
    product_names = _normalize_products(products)

    initial_status = checker(
        knowledge_base_root=root,
        products=product_names,
        verify_faiss=verify_existing_faiss,
    )

    reports: dict[str, dict[str, Any]] = {}

    for product in product_names:
        started_at = _utc_now()
        status_report = initial_status["products"][product]
        action, action_reason = _select_action(mode, status_report)

        raw_dir = root / "documents" / product / "raw"
        md_dir = root / "documents" / product / "md"
        vector_dir = root / "vector_db" / product
        source_files = _raw_source_files(raw_dir)

        base_report: dict[str, Any] = {
            "product": product,
            "requested_mode": mode,
            "selected_action": action,
            "action_reason": action_reason,
            "started_at": started_at,
            "paths": {
                "raw": str(raw_dir),
                "markdown": str(md_dir),
                "vector_db": str(vector_dir),
            },
            "initial_status": status_report["status"],
        }

        if not raw_dir.is_dir() or not source_files:
            base_report.update(
                {
                    "status": "blocked",
                    "error": (
                        "No supported source files were found in the product raw directory: "
                        f"{raw_dir}"
                    ),
                    "finished_at": _utc_now(),
                }
            )
            reports[product] = base_report
            if not continue_on_error:
                break
            continue

        if action == "none":
            base_report.update(
                {
                    "status": "skipped",
                    "source_file_count": len(source_files),
                    "finished_at": _utc_now(),
                }
            )
            reports[product] = base_report
            continue

        if action == "blocked":
            base_report.update(
                {
                    "status": "blocked",
                    "source_file_count": len(source_files),
                    "finished_at": _utc_now(),
                }
            )
            reports[product] = base_report
            if not continue_on_error:
                break
            continue

        run_id = uuid.uuid4().hex
        work_root = root / ".build" / f"{product}_{run_id}"
        generated_md_dir = work_root / "generated" / "md"
        generated_vector_dir = work_root / "generated" / "vector_db"
        backup_root = work_root / "backup"
        generated_md_dir.mkdir(parents=True, exist_ok=True)
        generated_vector_dir.mkdir(parents=True, exist_ok=True)

        try:
            conversion_summary = converter(
                source_dir=raw_dir,
                output_dir=generated_md_dir,
            )

            failures = conversion_summary.get("failed", [])
            if strict_conversion and failures:
                raise RuntimeError(
                    f"Document conversion failed for {len(failures)} file(s)."
                )

            index_summary = index_builder(
                md_dir=generated_md_dir,
                raw_dir=raw_dir,
                output_dir=generated_vector_dir,
                ollama_host=ollama_host,
                embedding_model=embedding_model,
                embedding_backend=embedding_backend,
                embedding_timeout=float(embedding_timeout),
                skip_bootstrap=bool(skip_bootstrap),
            )

            _validate_generated_index(generated_vector_dir)
            _write_manifest(
                manifest_path=generated_vector_dir / "manifest.json",
                product=product,
                action=action,
                raw_dir=raw_dir,
                source_files=source_files,
                embedding_backend=embedding_backend,
                embedding_model=embedding_model,
                ollama_host=ollama_host,
                conversion_summary=conversion_summary,
                index_summary=index_summary,
            )

            _commit_generated_directories(
                generated_md_dir=generated_md_dir,
                generated_vector_dir=generated_vector_dir,
                target_md_dir=md_dir,
                target_vector_dir=vector_dir,
                backup_root=backup_root,
            )

            final_status = checker(
                knowledge_base_root=root,
                products=[product],
                verify_faiss=verify_existing_faiss,
            )["products"][product]

            base_report.update(
                {
                    "status": "success",
                    "source_file_count": len(source_files),
                    "conversion_summary": conversion_summary,
                    "index_summary": index_summary,
                    "final_status": final_status["status"],
                    "ready": final_status["ready"],
                    "manifest": str(vector_dir / "manifest.json"),
                    "finished_at": _utc_now(),
                }
            )
            reports[product] = base_report

        except Exception as exc:
            base_report.update(
                {
                    "status": "failed",
                    "source_file_count": len(source_files),
                    "error": f"{type(exc).__name__}: {exc}",
                    "finished_at": _utc_now(),
                }
            )
            reports[product] = base_report
            if not continue_on_error:
                _remove_path(work_root)
                break
        finally:
            _remove_path(work_root)

    success_states = {"success", "skipped"}
    successful = all(
        report.get("status") in success_states for report in reports.values()
    ) and len(reports) == len(product_names)

    if successful and all(r["status"] == "skipped" for r in reports.values()):
        global_status = "no_action_needed"
    elif successful:
        global_status = "success"
    elif any(r.get("status") == "success" for r in reports.values()):
        global_status = "partial_success"
    else:
        global_status = "failed"

    return {
        "global_status": global_status,
        "success": successful,
        "mode": mode,
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "ollama_host": ollama_host,
        "started_at": initial_status.get("checked_at"),
        "finished_at": _utc_now(),
        "knowledge_base_root": str(root),
        "products": reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build or rebuild one product-isolated FAISS Knowledge Base."
    )
    parser.add_argument("--root", default="knowledge_base")
    parser.add_argument("--products", nargs="+", default=["volta", "norda"])
    parser.add_argument(
        "--mode", choices=["auto", "build", "rebuild"], default="auto"
    )
    parser.add_argument(
        "--embedding-backend",
        choices=["ollama", "sentence-transformers"],
        default="ollama",
        help="ollama=local Ollama /api/embed; sentence-transformers=in-process model (no server).",
    )
    parser.add_argument(
        "--embedding-model", default="nomic-embed-text:v1.5"
    )
    parser.add_argument(
        "--ollama-host",
        default="http://localhost:11434",
        help="Hostname or full base URL, for example http://localhost:11434.",
    )
    parser.add_argument("--embedding-timeout", type=float, default=600.0)
    parser.add_argument(
        "--skip-existing-faiss-check",
        action="store_true",
        help="Do not load existing index.faiss while deciding build/rebuild.",
    )
    parser.add_argument(
        "--allow-partial-conversion",
        action="store_true",
        help="Continue even when one convertible document fails.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first product failure.",
    )
    args = parser.parse_args()

    report = build_rebuild_knowledge_base(
        knowledge_base_root=args.root,
        products=args.products,
        mode=args.mode,
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        ollama_host=args.ollama_host,
        embedding_timeout=args.embedding_timeout,

        verify_existing_faiss=not args.skip_existing_faiss_check,
        strict_conversion=not args.allow_partial_conversion,
        continue_on_error=not args.stop_on_error,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
