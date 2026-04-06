from flask import Flask, render_template, request, send_file, jsonify
import cv2
import numpy as np
import io
import csv

from scripts.predict_defects1 import predict_defects

app = Flask(__name__)

latest_result = None
latest_log = []


# =========================
# HOME
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# PREDICT
# =========================
@app.route("/predict", methods=["POST"])
def predict():

    global latest_result, latest_log

    template = request.files["template"]
    test = request.files["test"]

    template_img = cv2.imdecode(
        np.frombuffer(template.read(), np.uint8), cv2.IMREAD_COLOR
    )
    test_img = cv2.imdecode(
        np.frombuffer(test.read(), np.uint8), cv2.IMREAD_COLOR
    )

    result, log_data = predict_defects(template_img, test_img)

    latest_result = result.copy()
    latest_log = log_data.copy()

    _, buffer = cv2.imencode('.jpg', result)

    return send_file(
        io.BytesIO(buffer),
        mimetype='image/jpeg'
    )


# =========================
# GET LOG (for table display)
# =========================
@app.route("/get_log")
def get_log():
    return jsonify(latest_log)


# =========================
# DOWNLOAD RESULT IMAGE
# =========================
@app.route("/download")
def download():

    global latest_result

    if latest_result is None:
        return "No result available", 404

    _, buffer = cv2.imencode('.jpg', latest_result)

    return send_file(
        io.BytesIO(buffer),
        mimetype='image/jpeg',
        as_attachment=True,
        download_name="pcb_result.jpg"
    )


# =========================
# DOWNLOAD CSV LOG
# =========================
@app.route("/download_csv")
def download_csv():

    global latest_log

    if not latest_log:
        return "No prediction log available", 404

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["Defect_Label", "Confidence", "X", "Y", "Width", "Height"])

    for row in latest_log:
        writer.writerow(row)

    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name="pcb_prediction_log.csv"
    )


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)