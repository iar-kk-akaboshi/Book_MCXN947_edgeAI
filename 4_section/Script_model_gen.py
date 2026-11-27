import tensorflow as tf
import numpy as np

# ==========================================
# 1. 学習データと期待値
# ==========================================
x_train = np.array([
    -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
    10, -9.5, -7.5, -5.5, -3.5,  -1.5, 1.5, 3.5, 5.5, 7.5 ], dtype=np.float32)

y_train = np.array([
   100, 81, 64, 49, 36, 25, 16, 9, 4, 1,
     0,  1,  4,  9, 16, 25, 36, 49, 64,81, 
   100, 90.25, 56.25, 30.25, 12.25, 2.25, 2.25, 12.25, 30.25, 56.25], dtype=np.float32)

# ==========================================
# 2. モデル作成
# ==========================================
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,), name="input"),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, name="output")   ])

# ==========================================
# 3. 学習条件の設定
# ==========================================
model.compile(
    optimizer='adam',
    loss='mse')

# ==========================================
# 4. 学習の実行
# ==========================================
history = model.fit(
    x_train,
    y_train,
    epochs=500,
    verbose=1 )

# ==========================================
# 5. Kerasモデル保存
# ==========================================
model.save("x_square_model.keras")

print("Keras Model Saved")

# ==========================================
# 6. 推論テスト
# ==========================================
test_x = np.array([
    -8.5, -2.5,  4.5, 8.5
], dtype=np.float32)

test_y = np.array([
    72.25, 6.25, 20.25, 72.25
], dtype=np.float32)

pred = model.predict(test_x)

print("\nPrediction Result")
for x, y, t in zip(test_x, pred, test_y):
    print(
        f"x={x:5.1f} "
        f"pred={y[0]:8.3f} "
        f"true={t:8.3f}"
    )

# ==========================================
# 7. TFLite変換
# ==========================================
converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

with open("x_square_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TFLite Model Saved")


