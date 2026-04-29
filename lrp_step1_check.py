import tensorflow as tf

print("TensorFlow version:", tf.__version__)

# iNNvestigate requires eager execution to be disabled
tf.compat.v1.disable_eager_execution()

import innvestigate

print("iNNvestigate imported successfully")
print("LRP environment check passed")