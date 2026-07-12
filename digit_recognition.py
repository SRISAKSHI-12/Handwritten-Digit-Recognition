import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf
from tensorflow import keras
import os

MODEL_NAME = "digit_model_cnn.h5"

# ==============================
# Train Model (Only First Time)
# ==============================
if not os.path.exists(MODEL_NAME):
    print("Training model...")

    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    model = keras.Sequential([
        keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        keras.layers.MaxPooling2D(2,2),
        keras.layers.Conv2D(64, (3,3), activation='relu'),
        keras.layers.MaxPooling2D(2,2),
        keras.layers.Flatten(),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(x_train, y_train, epochs=7)
    model.save(MODEL_NAME)

    print("Model saved!")

# ==============================
# Load Model
# ==============================
model = tf.keras.models.load_model(MODEL_NAME)

# ==============================
# Create Drawing Image
# ==============================
canvas_size = 280
image = Image.new("L", (canvas_size, canvas_size), 0)
draw_image = ImageDraw.Draw(image)

# ==============================
# Preprocess Function
# ==============================
def preprocess(img):
    img = img.resize((28, 28))
    img = np.array(img).astype("float32") / 255.0
    img = img.reshape(1, 28, 28, 1)
    return img

# ==============================
# Predict Function
# ==============================
def predict_digit():
    processed = preprocess(image)
    prediction = model.predict(processed)
    digit = np.argmax(prediction)
    confidence = round(np.max(prediction) * 100, 2)
    result_label.config(text=f"Predicted: {digit} ({confidence}%)")

# ==============================
# Draw Function
# ==============================
def draw(event):
    x, y = event.x, event.y
    r = 12
    canvas.create_oval(x-r, y-r, x+r, y+r, fill="white", outline="white")
    draw_image.ellipse([x-r, y-r, x+r, y+r], fill=255)

def clear_canvas():
    canvas.delete("all")
    draw_image.rectangle([0, 0, canvas_size, canvas_size], fill=0)
    result_label.config(text="Draw a digit")

# ==============================
# GUI Setup
# ==============================
app = tk.Tk()
app.title("Handwritten Digit Recognition - Accurate")
app.geometry("350x450")
app.resizable(False, False)

canvas = tk.Canvas(app, width=canvas_size, height=canvas_size, bg="black")
canvas.pack(pady=15)
canvas.bind("<B1-Motion>", draw)

tk.Button(app, text="Recognize", command=predict_digit).pack(pady=5)
tk.Button(app, text="Clear", command=clear_canvas).pack(pady=5)

result_label = tk.Label(app, text="Draw a digit", font=("Helvetica", 14))
result_label.pack(pady=10)

app.mainloop()