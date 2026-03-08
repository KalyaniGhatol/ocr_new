from flask import Flask, render_template, request
import cv2
import numpy as np
import easyocr
import os

app = Flask(__name__)

# Create uploads folder if not exists
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])  # English

def preprocess_image(file_bytes):
    # Convert bytes to OpenCV image
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Apply threshold for better OCR
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh, img

@app.route("/", methods=["GET", "POST"])
def index():
    extracted_text = ""
    image_path = None

    if request.method == "POST":
        if 'image' not in request.files:
            return "No file part"
        file = request.files['image']
        if file.filename == "":
            return "No selected file"

        # Preprocess image
        processed_img, original_img = preprocess_image(file.read())

        # OCR extraction
        results = reader.readtext(processed_img)
        extracted_text = "\n".join([text for (_, text, _) in results])

        # Optional: draw bounding boxes on original image
        for (bbox, text, prob) in results:
            top_left = tuple(map(int, bbox[0]))
            bottom_right = tuple(map(int, bbox[2]))
            cv2.rectangle(original_img, top_left, bottom_right, (0, 255, 0), 2)

        # Save highlighted image to display
        image_path = os.path.join(UPLOAD_FOLDER, file.filename)
        cv2.imwrite(image_path, original_img)

    return render_template("index.html", text=extracted_text, image_file=image_path)

if __name__ == "__main__":
    app.run(debug=True)
