# Image Colorization

A PyTorch image colorization project using a ResNet-18 encoder with a U-Net style decoder. It predicts color channels for a grayscale input. The original Kaggle training and testing notebook is in `training.ipynb`; its paths are specific to Kaggle and should be adjusted for your dataset.

## Colorize an image

1. Install Python and the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Download `best_resnet18_unet_colorization.pth` from the [Releases page](https://github.com/rahil-the-great/image-colorization/releases) once the checkpoint has been uploaded there, and place it in this folder. **The checkpoint has not yet been uploaded**, so ask the project owner for the file in the meantime.
3. Run:

   ```bash
   python colorize.py input.jpg --model best_resnet18_unet_colorization.pth --output colorized.png
   ```

The script runs on a CUDA GPU when available, otherwise on CPU. It resizes the image to 512 × 384 for prediction and restores its original dimensions for output. Training data is not needed for inference.

## Training

The Kaggle notebook trains on matching grayscale and color images. Its dataset and test-image paths refer to Kaggle input folders; update these paths before running it elsewhere. Running the first notebook cell starts training. The notebook also uses `tqdm` and `matplotlib`, which can be installed separately if needed.
