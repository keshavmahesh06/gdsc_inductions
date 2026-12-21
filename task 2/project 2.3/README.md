# Project 2.3 – Colour Image Compression Using K-Means

## 1. Project Overview

This project implements colour image compression using the K-Means clustering algorithm.

The objective is to reduce the number of colours in an image while preserving as much of its original visual quality as possible.

Three different images are compressed using different numbers of clusters. The results are compared to understand how the number of colours affects image quality, clustering performance, and storage efficiency.

## 2. Dataset

Three input images were used for this project:

- `image1.jpeg`
- `image2.jpeg`
- `image3.jpeg`

The images were loaded using the Pillow library and converted into RGB format.

Their dimensions are:

| Image | Height | Width | Total Pixels |
|---|---:|---:|---:|
| Image 1 | 452 | 678 | 306,456 |
| Image 2 | 678 | 452 | 306,456 |
| Image 3 | 740 | 415 | 307,100 |

Each pixel is represented by three features: Red, Green, and Blue (RGB).

## 3. Project Workflow

The project was implemented using the following steps:

### 1. Image Loading and Preprocessing
- Loaded all three images using Pillow.
- Converted the images into RGB format.
- Converted the images into NumPy arrays.
- Reshaped each image from `(height, width, 3)` into `(height × width, 3)`, treating each pixel as an individual data point.

### 2. K-Means Clustering
- Applied K-Means clustering independently to all three images.
- Tested the following numbers of clusters: K = 2, 4, 8, 16, and 32.
- Assigned each pixel to its nearest cluster centroid.
- Replaced each pixel's original RGB value with its assigned cluster centroid value.

### 3. Image Reconstruction
- Reshaped the compressed pixel arrays back into their original image dimensions.
- Displayed the original images alongside their compressed versions to compare image quality.

### 4. Inertia Analysis
- Calculated inertia for each value of K.
- Plotted inertia against the number of clusters to analyse clustering performance.
- Observed how inertia decreases as the number of clusters increases.

### 5. Storage Analysis

The theoretical storage requirements were calculated using the following formulas.

**Original Storage:**

\[
S_{\text{original}} = 24 \times H \times W
\]

**Compressed Storage:**

\[
S_{\text{compressed}} = (H \times W \times \log_2 K) + 24K
\]

**Storage Savings:**

\[
\text{Savings (\%)} =
\left(1-\frac{S_{\text{compressed}}}{S_{\text{original}}}\right)
\times 100
\]

Where:

- \(H\) = Image height
- \(W\) = Image width
- \(K\) = Number of clusters
- 24 = Number of bits required to represent one RGB pixel

These calculations provide theoretical storage estimates and do not account for file headers or encoding overhead.

## 4. Technologies Used

- **Python:** Main programming language.
- **NumPy:** Image-array manipulation and numerical operations.
- **Pandas:** Organising and analysing storage and inertia results.
- **Matplotlib:** Displaying images and generating comparison plots.
- **Pillow (PIL):** Loading and processing images.
- **Scikit-learn:** Implementing the K-Means clustering algorithm.

## 5. Results

K-Means clustering was successfully applied to all three images using five different values of K.

### Theoretical Storage Savings

| Number of Clusters (K) | Storage Savings |
|---:|---:|
| 2 | 95.83% |
| 4 | 91.67% |
| 8 | 87.50% |
| 16 | 83.33% |
| 32 | 79.16% |

### Key Observations

- **K = 2:** Produces heavily simplified images with significant loss of colour and detail.
- **K = 4 and 8:** Preserve more colour variation and improve visual quality.
- **K = 16 and 32:** Retain considerably more details and resemble the original images more closely.
- Inertia decreases as the number of clusters increases, indicating improved clustering accuracy.
- Theoretical storage savings decrease as K increases because more bits are required to represent the cluster assignments and colour centroids.
- All three images produce nearly identical storage savings because their dimensions are very similar.

The storage savings are theoretical estimates based on the implemented formula and do not represent actual JPEG or PNG file sizes.

## 6. Conclusion

In this project, K-Means clustering was used to perform colour image compression on three different images.

Each image was converted into a dataset of RGB pixel values, and K-Means was applied using 2, 4, 8, 16, and 32 clusters. The cluster centroids were used as representative colours to reconstruct the compressed images.

The results demonstrate that increasing the number of clusters improves image quality because more representative colours are available. However, this also reduces the amount of storage saved.

With 2 clusters, approximately 95.83% theoretical storage savings were achieved, while 32 clusters provided approximately 79.16% savings.

Overall, the project demonstrates the trade-off between image quality and storage efficiency. K-Means provides a simple and effective way to reduce the number of colours in an image while retaining its general visual appearance.

## 7. Coding Agent Declaration

**Coding Agent Used:** ChatGPT (OpenAI)

ChatGPT was used during the development of this project for:

- Understanding the project requirements and planning the implementation.
- Explaining the K-Means clustering algorithm and its application to image compression.
- Assisting with Python code implementation and debugging.
- Explaining image preprocessing, RGB pixel representation, and clustering.
- Assisting with inertia analysis and theoretical storage calculations.
- Preparing project documentation and interpreting results.

The generated code was reviewed, executed, and tested as part of the project development process.