# Sources and attribution

- Team's supplied `EXSU500_Kvasir_Project.ipynb`: model definition, fixed preprocessing,
  saved-checkpoint schema and Grad-CAM target. The notebook was inspected but not modified.
- Kvasir-SEG: Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*.
  https://github.com/DebeshJha/Kvasir-SEG and https://datasets.simula.no/kvasir-seg/
- U-Net: Ronneberger, Fischer and Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*.
  https://arxiv.org/abs/1505.04597
- Implementation library: segmentation_models_pytorch (MIT).
  https://github.com/qubvel-org/segmentation_models.pytorch
- Grad-CAM: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*.
  https://arxiv.org/abs/1610.02391
- Segmentation target adaptation: Jacob Gildenblat's semantic-segmentation Grad-CAM tutorial.
  https://jacobgil.github.io/pytorch-gradcam-book/Class%20Activation%20Maps%20for%20Semantic%20Segmentation.html
- Framework: Streamlit. https://docs.streamlit.io/
- PyTorch version pairing/CPU installation: https://pytorch.org/get-started/previous-versions/

Source licence applies to newly authored interface code only. Consult original licences and cite the
dataset and libraries in the manuscript. No dataset images or third-party example assets are bundled.
