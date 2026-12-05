from flask import Flask, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference import InvalidImageError, ModelUnavailableError, check_model_ready, predict_image


MAX_UPLOAD_BYTES = 8 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 64 * 1024


@app.get("/healthz")
def health():
    return jsonify({"status": "ok"})


@app.get("/readyz")
def ready():
    try:
        check_model_ready()
    except ModelUnavailableError:
        app.logger.exception("Classifier is not ready.")
        return jsonify({"status": "not_ready"}), 503
    return jsonify({"status": "ready"})


@app.post("/predict")
def predict():
    uploaded_file = request.files.get("file")
    if uploaded_file is None:
        return jsonify({"error": "Upload a PNG or JPEG image in the 'file' field."}), 400

    image_bytes = uploaded_file.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "The image must be 8 MB or smaller."}), 413

    try:
        prediction = predict_image(image_bytes)
    except InvalidImageError as exc:
        return jsonify({"error": str(exc)}), 400
    except ModelUnavailableError:
        app.logger.exception("Prediction unavailable because the classifier failed.")
        return jsonify({"error": "The classifier is temporarily unavailable."}), 503

    return jsonify({
        "class_id": prediction.class_id,
        "class_name": prediction.label,
        "scope": "Best match among the three tumor classes represented in training data.",
    })


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_error):
    return jsonify({"error": "The request must be 8 MB or smaller."}), 413


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


if __name__ == "__main__":
    check_model_ready()
    app.run(host="127.0.0.1", port=5000)
