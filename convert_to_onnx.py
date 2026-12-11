import tensorflow as tf
import tf2onnx
import onnx

# Load your best performing model from Dataset 2
model = tf.keras.models.load_model("saved_models/best_model_dataset2.h5")

# Check exact input shapes from your model
print("Model inputs:", [inp.shape for inp in model.inputs])

# Convert to ONNX (assuming input 1 is sequence (None, 100) and input 2 is features (None, 11))
spec = (
    tf.TensorSpec((None, 100), tf.float32, name=model.inputs[0].name.split(":")[0]),
    tf.TensorSpec((None, 11), tf.float32, name=model.inputs[1].name.split(":")[0]),
)

onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
onnx.save(onnx_model, "saved_models/best_model_dataset2.onnx")
print("✅ Exported saved_models/best_model_dataset2.onnx")
