import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory

from shipguard_service import DATA_DIR, PROJECT_ROOT, service

ASSETS_DIR = PROJECT_ROOT / "assets"

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.route("/")
def index():
    metrics = service.get_metrics()
    schema = service.get_ui_schema()
    return render_template("index.html", metrics=metrics, schema=schema)


@app.route("/assets/<path:filename>")
def serve_assets(filename: str):
    return send_from_directory(str(ASSETS_DIR), filename)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "service": "shipguard"})


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify({"ok": True, "metrics": service.get_metrics()})


@app.route("/api/sample-csv", methods=["GET"])
def api_sample_csv():
    sample_path = Path(DATA_DIR) / "sample_batch_orders.csv"
    if not sample_path.exists():
        return jsonify({"ok": False, "error": "Sample CSV is not available."}), 404
    return send_file(str(sample_path), as_attachment=True, download_name="shipguard_sample_orders.csv")


@app.route("/api/predict/single", methods=["POST"])
def api_predict_single():
    try:
        data = request.get_json(silent=True) or {}
        model_choice = data.pop("model_choice", "ensemble")
        lang = data.pop("lang", "en")
        result = service.predict_single(data, model_choice=model_choice, lang=lang)
        return jsonify({"ok": True, "result": result})
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Failed to predict order: {exc}"}), 500


@app.route("/api/predict/batch", methods=["POST"])
def api_predict_batch():
    try:
        model_choice = request.form.get("model_choice", "ensemble")
        lang = request.form.get("lang", "en")
        use_sample = request.form.get("use_sample") == "true"

        if use_sample:
            sample_path = Path(DATA_DIR) / "sample_batch_orders.csv"
            csv_bytes = sample_path.read_bytes()
        else:
            file = request.files.get("file")
            if file is None or not file.filename:
                msg = "Unggah file CSV terlebih dahulu." if lang == "id" else "Please upload a CSV file first."
                return jsonify({"ok": False, "error": msg}), 400
            csv_bytes = file.read()

        result = service.predict_batch(csv_bytes, model_choice=model_choice, lang=lang)
        return jsonify({"ok": True, "result": result})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Failed to process batch CSV: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
