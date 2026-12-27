# End-to-End Facial Recognition System on LFW

## Project Overview

This project implements an end-to-end facial recognition system using a custom deep learning model built with PyTorch.

The system learns 128-dimensional face embeddings using Triplet Loss. Images belonging to the same person should have similar embeddings, while images belonging to different people should have dissimilar embeddings.

The project uses the Labeled Faces in the Wild (LFW) dataset for training and evaluation.

## Project Objectives

- Explore and analyze the LFW dataset.
- Split identities into training, validation, and testing sets without identity overlap.
- Develop a custom CNN for face embedding extraction.
- Implement Triplet Loss.
- Compare Easy, Hard, and Semi-Hard triplet mining strategies.
- Train and evaluate a facial recognition model.
- Perform face verification and identification.
- Implement unknown-person rejection.
- Develop a FastAPI backend.
- Create a web-based frontend for face enrolment and recognition.

## Technologies Used

- Python 3.11
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- FastAPI
- HTML
- CSS
- JavaScript
- Bootstrap

## Project Structure

```text
facial-recognition-project/
│
├── backend/
│   ├── api/
│   └── services/
│
├── frontend/
│   ├── css/
│   ├── js/
│   └── index.html
│
├── dataset/
│   ├── lfw/
│   └── metadata/
│
├── outputs/
│   ├── plots/
│   ├── reports/
│   └── weights/
│
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── evaluation/
│
├── README.md
└── requirements.txt
```

## Dataset

The project uses the Labeled Faces in the Wild (LFW) dataset.

Dataset website:

http://vis-www.cs.umass.edu/lfw/

Download:

https://ndownloader.figshare.com/files/5976018

The dataset contains 13,233 face images belonging to 5,749 identities.

Dataset exploration includes:
- Total number of identities.
- Total number of images.
- Images per identity.
- Identity distribution.
- Dataset imbalance analysis.

The dataset is divided into training, validation, and testing sets based on identities rather than individual images. This ensures that test identities are unseen during training.

**Note:** The dataset is not included in this GitHub repository and must