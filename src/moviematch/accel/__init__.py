"""GPU inference for the Phase 5 two-tower model: ONNX, TensorRT FP32/FP16/INT8 and Triton.

Needs the packages in ``accel/requirements-colab.txt`` and an NVIDIA GPU, except for the export
graph itself, which runs on the CPU too (the tests check it against :class:`TwoTower`).
"""
