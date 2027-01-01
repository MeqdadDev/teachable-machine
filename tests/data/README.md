# Test model

`keras_model.h5` and `labels.txt` are a real Teachable Machine image model with two classes, in the
format the site exports.

- **Source:** `snippets/converter/image/test/image-model.zip` in
  [googlecreativelab/teachablemachine-community](https://github.com/googlecreativelab/teachablemachine-community),
  by Google LLC, under the Apache License 2.0 (`LICENSE-APACHE-2.0.txt`).
- **Changes:** converted from TensorFlow.js to Keras `.h5` with the versions Google's own converter
  uses, `tensorflowjs` 2.0.1 and `tensorflow` 2.3.0:

  ```bash
  tensorflowjs_converter --input_format tfjs_layers_model --output_format keras model.json keras_model.h5
  ```

  `labels.txt` was written from the class names in the model's `metadata.json`.

The file has both features that Keras 3 can't load by itself: nested `Sequential` models and a
`groups` setting in its `DepthwiseConv2D` layers.

The expected predictions in `tests/test_exported_model.py` were calculated with TensorFlow 2.3.0.
