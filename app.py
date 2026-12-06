

from __future__ import annotations

import ast
import ipaddress
import logging
import os
import shutil
import socket
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import joblib
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from radon.complexity import cc_visit
from radon.raw import analyze as radon_raw_analyze
from radon.visitors import Class as RadonClass
from radon.visitors import Function as RadonFunction

# ---------------------------------------------------------------------------
# Configuration & App Initialization
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "models" / "django_bug_predictor_v1.pkl"))

MAX_UPLOAD_BYTES = 2 * 1024 * 1024        # 2 MB limit for single file uploads
MAX_REPO_FILE_BYTES = 512 * 1024          # 512 KB per Python file during repo scan
MAX_REPO_FILES = 500                      # Upper bound on scanned .py files per repo
GIT_CLONE_TIMEOUT_SECONDS = 60            # Prevent hanging git clone processes
IGNORED_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", ".tox", "dist", "build"}

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bug_predictor")

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Configure CORS for API routes (override CORS_ORIGINS in production, e.g. "https://app.example.com")
cors_origins_env = os.environ.get("CORS_ORIGINS", "*").strip()
allowed_origins: str | list[str] = (
    "*" if cors_origins_env == "*" else [o.strip() for o in cors_origins_env.split(",") if o.strip()]
)
CORS(app, resources={r"/api/*": {"origins": allowed_origins}})


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

model: Any = None
model_load_error: str | None = None


def load_model(path: Path) -> Any:
    """Load the serialized scikit-learn/joblib bug predictor model from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at: {path}")
    return joblib.load(path)


try:
    model = load_model(MODEL_PATH)
    logger.info("Loaded bug predictor model from %s", MODEL_PATH)
except Exception as exc:
    model_load_error = str(exc)
    logger.warning("Could not load model from %s: %s", MODEL_PATH, exc)


# ---------------------------------------------------------------------------
# Metrics Extraction & Prediction Helpers
# ---------------------------------------------------------------------------

def extract_python_metrics(source_code: str) -> dict[str, int]:
    """
    Parse Python source code and extract static metrics using Radon.

    Returns:
        dict with keys: loc, complexity, functions, classes
    Raises:
        SyntaxError / IndentationError / ValueError if the source cannot be parsed.
    """
    # Validate syntax explicitly first so line/offset metadata is accurate
    ast.parse(source_code)

    raw_stats = radon_raw_analyze(source_code)
    blocks = cc_visit(source_code)

    # cc_visit returns Class blocks AND Function blocks (including class methods).
    # Summing only Function blocks avoids double-counting class method complexity.
    function_blocks = [b for b in blocks if isinstance(b, RadonFunction)]
    class_blocks = [b for b in blocks if isinstance(b, RadonClass)]

    total_complexity = sum(int(b.complexity) for b in function_blocks)

    return {
        "loc": int(raw_stats.loc),
        "complexity": int(total_complexity),
        "functions": len(function_blocks),
        "classes": len(class_blocks),
    }


def _build_feature_row(metrics: dict[str, int], estimator: Any) -> list[list[float]]:
    """
    Arrange metrics in the exact feature order expected by the trained model.
    Defaults to [loc, complexity, functions, classes] if feature_names_in_ is absent.
    """
    default_order = ["loc", "complexity", "functions", "classes"]
    feature_names = getattr(estimator, "feature_names_in_", None)

    if feature_names is not None:
        ordered = [float(metrics.get(str(name), 0)) for name in feature_names]
        return [ordered]

    return [[float(metrics[key]) for key in default_order]]


def predict_from_metrics(metrics: dict[str, int]) -> tuple[str, float]:
    """
    Run inference with the loaded model and return (prediction_label, risk_probability).
    """
    if model is None:
        raise RuntimeError(f"ML model is not loaded: {model_load_error or 'unknown error'}")

    features = _build_feature_row(metrics, model)
    raw_pred = model.predict(features)[0]

    # Resolve probability of the positive ("Buggy" / 1) class
    risk_prob: float
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = list(getattr(model, "classes_", []))
        buggy_idx = _resolve_buggy_class_index(classes, len(probs))
        risk_prob = float(probs[buggy_idx])
    else:
        risk_prob = 1.0 if _is_buggy_label(raw_pred) else 0.0

    prediction = "Buggy" if _is_buggy_label(raw_pred) else "Clean"
    return prediction, round(risk_prob, 4)


def _is_buggy_label(label: Any) -> bool:
    if isinstance(label, str):
        return label.strip().lower() in {"buggy", "1", "true", "yes"}
    return bool(int(label) == 1)


def _resolve_buggy_class_index(classes: list[Any], prob_len: int) -> int:
    for idx, cls in enumerate(classes):
        if _is_buggy_label(cls):
            return idx
    return 1 if prob_len > 1 else 0


# ---------------------------------------------------------------------------
# Security Helpers for Repository Cloning & Cleanup
# ---------------------------------------------------------------------------

def validate_repo_url(repo_url: str) -> str:
    """
    Validate a Git repository URL to prevent argument injection and SSRF.
    Only public HTTPS repository URLs are permitted.
    """
    cleaned = repo_url.strip()
    if not cleaned or len(cleaned) > 2048:
        raise ValueError("Repository URL must be a non-empty string up to 2048 characters.")
    if cleaned.startswith("-") or any(ch.isspace() for ch in cleaned):
        raise ValueError("Repository URL contains invalid leading dashes or whitespace.")

    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise ValueError("Only HTTPS repository URLs are allowed.")
    if not parsed.hostname or not parsed.path or parsed.path == "/":
        raise ValueError("Repository URL must include a valid host and repository path.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in repository URLs are not permitted.")

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise ValueError("Local or internal hostnames are not permitted.")

    # Resolve DNS and block loopback, private, link-local, multicast, or reserved IPs
    try:
        addr_infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve repository host '{hostname}'.") from exc

    if not addr_infos:
        raise ValueError(f"No network addresses resolved for '{hostname}'.")

    for info in addr_infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError("Repository host resolves to a restricted network address.")

    return cleaned


def _handle_remove_readonly(func: Any, path: str, _exc_info: Any) -> None:
    """Ensure read-only files (such as .git pack objects) can be deleted cleanly."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.route("/api/health", methods=["GET"])
def health_check():
    """Lightweight health check endpoint reporting model availability."""
    return jsonify(
        {
            "status": "ok" if model is not None else "degraded",
            "model_loaded": model is not None,
            "model_path": str(MODEL_PATH),
        }
    ), (200 if model is not None else 503)


@app.route("/api/predict", methods=["POST"])
def predict_file():
    """
    Accept a Python file upload ('file'), extract Radon metrics, and return bug risk prediction.
    """
    if model is None:
        return (
            jsonify(
                {
                    "error": "Prediction model is unavailable.",
                    "details": model_load_error,
                }
            ),
            503,
        )

    if "file" not in request.files:
        return jsonify({"error": "No file part provided. Expected multipart field 'file'."}), 400

    uploaded_file = request.files["file"]
    filename = (uploaded_file.filename or "").strip()

    if not filename:
        return jsonify({"error": "Uploaded file must have a filename."}), 400
    if not filename.lower().endswith(".py"):
        return jsonify({"error": "Only Python (.py) files are supported."}), 400

    raw_bytes = uploaded_file.read()
    try:
        source_code = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return jsonify({"error": "Uploaded file must be valid UTF-8 encoded Python source code."}), 400

    try:
        metrics = extract_python_metrics(source_code)
    except (SyntaxError, IndentationError) as exc:
        return (
            jsonify(
                {
                    "error": "Syntax error in uploaded Python file.",
                    "details": exc.msg or str(exc),
                    "line": exc.lineno,
                    "offset": exc.offset,
                }
            ),
            422,
        )
    except Exception as exc:
        logger.exception("Unexpected error analyzing %s", filename)
        return jsonify({"error": "Failed to analyze Python source metrics.", "details": str(exc)}), 422

    try:
        prediction, risk_probability = predict_from_metrics(metrics)
    except Exception as exc:
        logger.exception("Model inference failed for %s", filename)
        return jsonify({"error": "Model prediction failed.", "details": str(exc)}), 500

    return (
        jsonify(
            {
                "filename": os.path.basename(filename),
                "prediction": prediction,
                "risk_probability": risk_probability,
                "metrics": metrics,
            }
        ),
        200,
    )


@app.route("/api/analyze-repo", methods=["POST"])
def analyze_repo():
    """
    Clone a public Git repository into a temporary directory, analyze all .py files,
    return predictions sorted by risk score descending, and clean up the temp directory.
    """
    if model is None:
        return (
            jsonify(
                {
                    "error": "Prediction model is unavailable.",
                    "details": model_load_error,
                }
            ),
            503,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("repo_url"), str):
        return jsonify({"error": "JSON body with a string 'repo_url' field is required."}), 400

    try:
        repo_url = validate_repo_url(payload["repo_url"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    temp_dir = tempfile.mkdtemp(prefix="bug_predictor_repo_")
    repo_dir = os.path.join(temp_dir, "repo")
    repo_root_real = os.path.realpath(repo_dir)

    try:
        git_env = os.environ.copy()
        git_env["GIT_TERMINAL_PROMPT"] = "0"

        clone_cmd = [
            "git",
            "clone",
            "--depth=1",
            "--single-branch",
            "--no-tags",
            "-c",
            "core.symlinks=false",
            "-c",
            "core.hooksPath=/dev/null",
            "--",
            repo_url,
            repo_dir,
        ]

        result = subprocess.run(
            clone_cmd,
            capture_output=True,
            text=True,
            timeout=GIT_CLONE_TIMEOUT_SECONDS,
            env=git_env,
            shell=False,
            check=False,
        )

        if result.returncode != 0:
            stderr_preview = (result.stderr or "Git clone failed.").strip().splitlines()[-1]
            return (
                jsonify(
                    {
                        "error": "Failed to clone repository.",
                        "details": stderr_preview,
                    }
                ),
                400,
            )

        repo_root_real = os.path.realpath(repo_dir)
        analyzed_files: list[dict[str, Any]] = []
        skipped_files: list[dict[str, Any]] = []

        for current_root, dirnames, filenames in os.walk(repo_dir, followlinks=False):
            # Prune non-source directories in place
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]

            for fname in filenames:
                if not fname.lower().endswith(".py"):
                    continue

                if len(analyzed_files) + len(skipped_files) >= MAX_REPO_FILES:
                    break

                full_path = os.path.join(current_root, fname)
                rel_path = os.path.relpath(full_path, repo_dir).replace(os.sep, "/")

                # Skip symlinks and verify resolved path remains strictly inside cloned repo
                if os.path.islink(full_path):
                    skipped_files.append({"file": rel_path, "reason": "Symlink skipped"})
                    continue

                resolved_file = os.path.realpath(full_path)
                if not resolved_file.startswith(repo_root_real + os.sep):
                    skipped_files.append({"file": rel_path, "reason": "Path outside repository boundary"})
                    continue

                try:
                    file_size = os.path.getsize(full_path)
                    if file_size > MAX_REPO_FILE_BYTES:
                        skipped_files.append({"file": rel_path, "reason": "File exceeds 512 KB analysis limit"})
                        continue

                    with open(full_path, "r", encoding="utf-8") as fp:
                        source_code = fp.read()

                    metrics = extract_python_metrics(source_code)
                    prediction, risk_probability = predict_from_metrics(metrics)

                    analyzed_files.append(
                        {
                            "file": rel_path,
                            "prediction": prediction,
                            "risk_probability": risk_probability,
                            "metrics": metrics,
                        }
                    )
                except (SyntaxError, IndentationError) as exc:
                    skipped_files.append(
                        {
                            "file": rel_path,
                            "reason": f"SyntaxError at line {exc.lineno}: {exc.msg}",
                        }
                    )
                except UnicodeDecodeError:
                    skipped_files.append({"file": rel_path, "reason": "Non-UTF-8 encoding"})
                except OSError as exc:
                    skipped_files.append({"file": rel_path, "reason": f"Read error: {exc.strerror}"})

            if len(analyzed_files) + len(skipped_files) >= MAX_REPO_FILES:
                break

        # Sort highest risk first
        analyzed_files.sort(key=lambda item: item["risk_probability"], reverse=True)

        buggy_count = sum(1 for item in analyzed_files if item["prediction"] == "Buggy")
        clean_count = len(analyzed_files) - buggy_count

        return (
            jsonify(
                {
                    "repo_url": repo_url,
                    "total_files_analyzed": len(analyzed_files),
                    "buggy_count": buggy_count,
                    "clean_count": clean_count,
                    "files": analyzed_files,
                    "skipped_files": skipped_files,
                }
            ),
            200,
        )

    except subprocess.TimeoutExpired:
        return (
            jsonify(
                {
                    "error": f"Repository clone timed out after {GIT_CLONE_TIMEOUT_SECONDS} seconds.",
                }
            ),
            504,
        )
    except FileNotFoundError:
        return jsonify({"error": "git executable is not installed on the server."}), 500
    except Exception as exc:
        logger.exception("Unexpected error analyzing repository %s", repo_url)
        return jsonify({"error": "Failed to analyze repository.", "details": str(exc)}), 500
    finally:
        # Always clean up the temporary directory
        shutil.rmtree(temp_dir, onerror=_handle_remove_readonly)


# ---------------------------------------------------------------------------
# Static Frontend Serving & Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(413)
def handle_file_too_large(_error):
    return jsonify({"error": f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."}), 413


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    """Serve static assets from the frontend/ directory with SPA fallback."""
    if path.startswith("api/"):
        return jsonify({"error": "API endpoint not found."}), 404

    if not FRONTEND_DIR.is_dir():
        return (
            jsonify(
                {
                    "message": "Flask Bug Predictor API is running. Place frontend build files in the 'frontend/' folder."
                }
            ),
            200,
        )

    frontend_real = os.path.realpath(str(FRONTEND_DIR))
    if path:
        candidate = os.path.realpath(os.path.join(frontend_real, path))
        if candidate.startswith(frontend_real + os.sep) and os.path.isfile(candidate):
            return send_from_directory(str(FRONTEND_DIR), path)

    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    return jsonify({"error": "Frontend index.html not found in frontend/ directory."}), 404


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
