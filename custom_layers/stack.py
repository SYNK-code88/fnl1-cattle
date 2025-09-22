import tensorflow as tf
from tensorflow.keras.layers import Layer

class Stack(Layer):
    def __init__(self, **kwargs):
        super(Stack, self).__init__(**kwargs)

    def call(self, inputs):
        return tf.stack(inputs, axis=1)

    def get_config(self):
        config = super(Stack, self).get_config()
        return config
