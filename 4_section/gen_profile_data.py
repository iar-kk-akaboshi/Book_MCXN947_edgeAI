import os
import shutil
import numpy as np

OUTPUT_DIR = "data"

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR)

# -10～10 の代表点
test_values = np.array([
    -10.0,-8.0,-6.0,-4.0,-2.0,0.0,2.0,4.0,6.0,10.0
], dtype=np.float32)

for i, value in enumerate(test_values):

    input_data = np.array([[value]], dtype=np.float32)

    filename = os.path.join(
        OUTPUT_DIR,
        f"input_{i:03d}.bin"
    )

    input_data.tofile(filename)

    print(
        f"Generated {filename} "
        f"value={value}"
    )

print("Done")