import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import tensorflow as tf

device_name = tf.test.gpu_device_name()
if not device_name:
    raise SystemError("GPU device not found")

print("Found GPU at: {}".format(device_name))

import jax

with jax.profiler.trace("tmp/tensorboard"):
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (5000, 5000))
    y = x @ x
    y.block_until_ready()
