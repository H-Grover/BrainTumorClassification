import traceback
import numpy as np
import tensorflow as tf

tf.compat.v1.disable_eager_execution()

import innvestigate
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

MODEL_PATH = "brain_tumor_model.keras"
IMAGE_PATH = "Brain_MRI_Dataset/brain_glioma/brain_glioma_0001.jpg"
IMG_SIZE = (224, 224)

print("Step 1: starting")

try:
    model = load_model(MODEL_PATH)
    print("Step 2: model loaded")

    model_wo_sm = innvestigate.model_wo_softmax(model)
    print("Step 3: softmax removed")

    analyzer = innvestigate.create_analyzer(
        "lrp.epsilon",
        model_wo_sm,
        neuron_selection_mode="max_activation"
    )
    print("Step 4: analyzer created")

    img = load_img(IMAGE_PATH, target_size=IMG_SIZE)
    x = img_to_array(img).astype("float32")
    x = np.expand_dims(x, axis=0)
    print("Step 5: image loaded", x.shape)

    preds = model.predict(x)
    print("Step 6: prediction done", preds)

    analysis = analyzer.analyze(x)
    print("Step 7: analysis done", analysis.shape)

except Exception as e:
    print("\nERROR OCCURRED:")
    print(type(e).__name__, str(e))
    print("\nTRACEBACK:")
    traceback.print_exc(limit=8)