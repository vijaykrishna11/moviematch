# Sources checked in Phase 0 (December 2026)

Dataset
* ml-32m README: https://files.grouplens.org/datasets/movielens/ml-32m-README.html
* MovieLens 32M page: https://grouplens.org/datasets/movielens/32m/
* MovieLens 100K README (license conditions): https://files.grouplens.org/datasets/movielens/ml-100k-README.txt
* Harper and Konstan (2015): https://doi.org/10.1145/2827872

Libraries and versions
* PySpark 4.3.0 (Python >= 3.11): https://pypi.org/project/pyspark/
* Spark 4.1.3 overview (Java 17/21, Python 3.10+): https://spark.apache.org/docs/4.1.3/
* PySpark upgrade guide (4.2: PyArrow >= 18): https://spark.apache.org/docs/4.2.0/api/python/migration_guide/pyspark_upgrade.html
* LightGBM 4.7.0: https://pypi.org/project/lightgbm/
* LightGBM parameters (lambdarank, label_gain, query data): https://lightgbm.readthedocs.io/en/latest/Parameters.html
* faiss-cpu 1.16.1: https://pypi.org/project/faiss-cpu
* FastAPI 0.168.0: https://www.pypi.org/project/fastapi
* Streamlit 1.68.0: https://pypi.org/pypi/streamlit
* PyTorch: https://pytorch.org/get-started/locally/

Two-tower framework decision
* TensorFlow Recommenders 0.7.7 (classifiers up to Python 3.10): https://pypi.org/project/tensorflow-recommenders
* TensorFlow Recommenders releases (v0.7.6 adds tf-keras): https://www.github.com/tensorflow/recommenders/releases
* What's new in TensorFlow 2.22 (fixes and dependency updates only): https://developers.googleblog.com/whats-new-in-tensorflow-222/
* Keras Recommenders (pre-1.0): https://keras.io/keras_rs/

Locked versions for this repo are in `uv.lock`. PySpark warns that pandas 3 is not fully
supported yet, so pandas is pinned below 3.
