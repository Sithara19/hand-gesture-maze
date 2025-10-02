import os
import numpy as np
import tensorflow as tf

class PointHistoryClassifier(object):
    def __init__(self, model_path=None, num_threads=1):
        # If no path is given, use the tflite in this folder
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'point_history_classifier.tflite'
            )

        self.interpreter = tf.lite.Interpreter(model_path=model_path,
                                               num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def classify(self, point_history):
        # Convert point history to NumPy array and add batch dimension
        input_data = np.array(point_history, dtype=np.float32)
        input_data = np.expand_dims(input_data, axis=0)
        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        # Run inference
        self.interpreter.invoke()
        # Get output and return class with highest probability
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        return np.argmax(output_data[0])

    # Make it callable like a function
    def __call__(self, point_history):
        return self.classify(point_history)
