# Final-Project
This is a final project repository

Block 1: Environment Setup & Global Configuration
Imports dependencies, enables GPU acceleration, and fixes random seeds (42) for reproducibility. Defines the `FAST_TEST` switch (10-class quick test vs. full 100-class scale, l = 1.00–1.99) and stores all hyperparameters, pooling settings, and file paths in `CONFIG`.

Block 2: OAM Physics Simulator & Visual Verification
Implements the GPU-accelerated `OAMSimulator` (2D FFT on a 1024×1024 grid, circular-apertured Gaussian beam) to generate fractional OAM Fraunhofer diffraction patterns with rotating phase discontinuities (`Φ - φ0`). Outputs are center-cropped (160×160), square-root normalized, resized to 224×224 `uint8` grayscale, and plotted for `l = 1.28–1.31` and varying `φ0` to verify against Fig. 3(a) and 3(b).

Block 3: Dataset Generation, Splitting & PyTorch DataLoader
Batch-generates OAM diffraction patterns across uniformly sampled initial phases, performs a per-class 90%/10% train/test split on unseen phases, and saves the dataset to an `.npz` file. Wraps the data in `OAMDataset` (applying online intensity, shift, and Gaussian noise augmentation for training, and fixed-seed noise for testing) and builds the PyTorch `DataLoader` pipelines.

Block 4: Custom ORNN Architecture & Shape Verification
Implements the DenseNet-121-based ORNN from scratch for 1-channel 224×224 inputs, featuring four dense blocks (6, 12, 24, 16 units; k = 32), three 0.5-compression transition layers, Kaiming initialization, and a switchable pooling mode (`"max"` with GMP vs. `"avg"` baseline). Runs a dummy forward pass to confirm tensor shapes and total parameters.

Block 5: Model Training, Validation & Checkpointing
Trains the ORNN with Cross-Entropy loss, SGD (`lr = 0.001`, `momentum = 0.9`, FC-only weight decay `0.01`), and `MultiStepLR` decay (`gamma = 0.1` at configured milestones). Evaluates on unseen test phases each epoch, saves the best-performing model weights, and archives the training/validation history to an `.npz` file.

Block 6: Model Evaluation & Result Visualization
Loads the best saved `ORNN` weights to evaluate overall test accuracy, computes the transposed 10×10 confusion matrix for `l = 1.25–1.34`, and reads `train_history.npz` to plot the annotated confusion matrix alongside the training and validation accuracy curves (reproducing Fig. 4(a) and 4(b)).
