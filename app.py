
import os
import io
import time

from flask import Flask, render_template, request
from PIL import Image, ImageOps
from ultralytics import YOLO

from cloud_classifier import CloudClassifier

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load the trained AI model
model = YOLO("final.pt")

# Separate cloud-type model. The weather feature still works without it.
try:
    cloud_model = CloudClassifier("cloud.pt") if os.path.exists("cloud.pt") else None
except Exception as error:
    print("Could not load cloud model:", error)
    cloud_model = None

# Create image storage folder
IMAGE_FOLDER = os.path.join("static", "images")
os.makedirs(IMAGE_FOLDER, exist_ok=True)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/objectdetection", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "Please upload an image.", 400

    image_file = request.files["image"]

    if image_file.filename == "":
        return "Please select an image.", 400

    try:
        # Read and correct uploaded image
        image = Image.open(io.BytesIO(image_file.read()))
        image = ImageOps.exif_transpose(image).convert("RGB")

        # Run AI prediction
        prediction = model.predict(
            source=image,
            verbose=False
        )[0]

        probabilities = prediction.probs.data.tolist()

        best_index = prediction.probs.top1
        best_class = model.names[best_index].capitalize()
        confidence = float(prediction.probs.top1conf) * 100

        # Prepare all prediction scores
        scores = []

        for i in range(len(probabilities)):
            scores.append({
                "name": model.names[i].capitalize(),
                "confidence": round(float(probabilities[i]) * 100, 2)
            })

        scores.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        # Save uploaded image for result page
        image_path = os.path.join(IMAGE_FOLDER, "temp.png")
        image.save(image_path, format="PNG")

        # Cloud type: a failure here must not hide the weather result
        cloud = None
        if cloud_model is not None:
            try:
                cloud = cloud_model.identify(image)
            except Exception as error:
                print("Cloud prediction error:", error)

        return render_template(
            "object_detection.html",
            result=[best_class, round(confidence, 2)],
            scores=scores,
            cloud=cloud,
            version=int(time.time())
        )

    except Exception as error:
        print("Prediction error:", error)
        return "Unable to process this image. Please try another image.", 400


if __name__ == "__main__":
    app.run(debug=True)
