from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from collections import deque

from modules.utils import Vector_Normalization


app = Flask(__name__)

actions = [
    'ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅅ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
    'ㅏ', 'ㅑ', 'ㅓ', 'ㅕ', 'ㅗ', 'ㅛ', 'ㅜ', 'ㅠ', 'ㅡ', 'ㅣ',
    'ㅐ', 'ㅒ', 'ㅔ', 'ㅖ', 'ㅢ', 'ㅚ', 'ㅟ'
]

seq_length = 10
seq = deque(maxlen=seq_length)

action_seq = deque(maxlen=3)
last_action = None

MODEL_PATH = "models/multi_hand_gesture_classifier.tflite"

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model input shape:", input_details[0]["shape"])
print("Model output shape:", output_details[0]["shape"])
print("Number of actions:", len(actions))


@app.route("/")
def index():
    return render_template("index.html")


def make_feature_from_hand(hand):
    joint = np.zeros((42, 2), dtype=np.float32)

    for j, lm in enumerate(hand):
        joint[j] = [lm["x"], lm["y"]]

    vector, angle_label = Vector_Normalization(joint)

    d = np.concatenate([
        vector.flatten(),
        angle_label.flatten()
    ])

    return d.astype(np.float32)


@app.route("/predict", methods=["POST"])
def predict():
    global last_action

    data = request.get_json()
    hands = data.get("hands", [])

    if len(hands) == 0:
        seq.clear()
        action_seq.clear()
        last_action = None

        return jsonify({
            "prediction": "Waiting for hand..."
        })

    hand = hands[0]

    try:
        d = make_feature_from_hand(hand)
    except Exception as e:
        print("Feature error:", e)
        return jsonify({
            "prediction": "Feature error"
        })

    seq.append(d)

    if len(seq) < seq_length:
        return jsonify({
            "prediction": "Collecting..."
        })

    input_data = np.expand_dims(
        np.array(seq, dtype=np.float32),
        axis=0
    )

    try:
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()

        y_pred = interpreter.get_tensor(output_details[0]["index"])[0]

        i_pred = int(np.argmax(y_pred))
        conf = float(y_pred[i_pred])

        if conf < 0.9:
            return jsonify({
                "prediction": "Unknown"
            })

        action = actions[i_pred]
        action_seq.append(action)

        if len(action_seq) < 3:
            return jsonify({
                "prediction": "Checking..."
            })

        # 원본 코드처럼 같은 예측이 3번 연속 나왔을 때만 인정
        if action_seq[0] == action_seq[1] == action_seq[2]:
            this_action = action

            if last_action != this_action:
                last_action = this_action

            prediction = f"{this_action} ({conf:.2f})"
        else:
            prediction = "Checking..."

    except Exception as e:
        print("Prediction error:", e)
        prediction = "Model error"

    return jsonify({
        "prediction": prediction
    })


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
"""
from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
from collections import deque

from modules.utils import Vector_Normalization


app = Flask(__name__)

# Ghoney99 코드 기준
seq_length = 10

# 반드시 Ghoney99 학습 코드의 actions 순서와 똑같아야 함
actions = [
    'ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅅ', 'ㅇ', 'ㅈ', 'ㅊ',
    'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
    'ㅏ', 'ㅑ', 'ㅓ', 'ㅕ', 'ㅗ', 'ㅛ', 'ㅜ', 'ㅠ', 'ㅡ', 'ㅣ',
    'ㅐ', 'ㅒ', 'ㅔ', 'ㅖ'
]

seq = deque(maxlen=seq_length)

MODEL_PATH = "models/multi_hand_gesture_classifier.tflite"

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model input shape:", input_details[0]["shape"])
print("Model output shape:", output_details[0]["shape"])


@app.route("/")
def index():
    return render_template("index.html")


def make_feature_from_hand(hand):

    joint = np.zeros((21, 2), dtype=np.float32)

    for i, lm in enumerate(hand):
        joint[i] = [lm["x"], lm["y"]]

    v, angle_label = Vector_Normalization(joint)

    # Ghoney99 코드 방식에 맞게 feature 생성
    # 보통 v.flatten() 40개 + angle 15개 = 55개
    feature = np.concatenate([
        v.flatten(),
        angle_label.flatten()
    ])

    return feature.astype(np.float32)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    hands = data.get("hands", [])

    if len(hands) == 0:
        seq.clear()
        return jsonify({
            "prediction": "Waiting for hand..."
        })

    # 일단 첫 번째 손만 사용
    hand = hands[0]

    try:
        feature = make_feature_from_hand(hand)
    except Exception as e:
        print("Feature error:", e)
        return jsonify({
            "prediction": "Feature error"
        })

    seq.append(feature)

    if len(seq) < seq_length:
        return jsonify({
            "prediction": "Collecting..."
        })

    input_data = np.expand_dims(np.array(seq, dtype=np.float32), axis=0)

    try:
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()

        output_data = interpreter.get_tensor(output_details[0]["index"])[0]

        pred_idx = int(np.argmax(output_data))
        confidence = float(output_data[pred_idx])

        if confidence < 0.7:
            prediction = "Unknown"
        else:
            prediction = f"{actions[pred_idx]} ({confidence:.2f})"

    except Exception as e:
        print("Prediction error:", e)
        prediction = "Model error"

    return jsonify({
        "prediction": prediction
    })


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)"""