# Retinal Vessel Tree-based Identification by Feature Matching

Simone Bonfrate, Faculty of computer science (FIC), University of Coruna (UDC), Coruna, Spain.
s.bonfrate@udc.es

Christian Vitucci, Faculty of computer science (FIC), University of Coruna (UDC), Coruna, Spain, christian.vitucci@udc.es

## NOTE

This report refers to the first release of this project (for further details, you can explore 1.0.0 branch)

## ABSTRACT

This project presents an advanced Python-based system that utilizes computer vision techniques for accurate retinal image matching. By leveraging the unique and immutable structure of retinal vessel trees, the system addresses challenges in biometric identification, such as variations in image orientation, lighting conditions, and noise. The pipeline consists of three main tasks: optic disc detection using template matching, vessel tree extraction through morphological processing and inverse thresholding, and vessel tree matching via feature-based methods. The methodology employs Contrast Limited Adaptive Histogram Equalization (CLAHE) to enhance local contrast without amplifying noise, while keypoint detection and descriptor generation are performed using the Accelerated KAZE (AKAZE) algorithm. Matching is refined through a brute-force approach with Hamming distance and RANSAC-based homography, producing a similarity score ranging from 0 to 1 to quantify vessel tree correspondence. Experimental validation on a controlled dataset demonstrated the approach's effectiveness, achieving over  $90\%$  accuracy in most cases and successfully differentiating unmatched trees.

Tags:<br>
computer vision, object detection

## I. INTRODUCTION

Retinal vessel tree analysis is a reliable biometric technique due to the unique and invariant structure of retinal vascular patterns, making it a valuable tool for secure identification in fields such as healthcare, forensic investigations, and access control. However, practical implementation faces significant challenges due to variations in image orientation, lighting conditions, and the presence of artefacts like noise or blurring. Additionally, differences in acquisition methods can introduce transformations, further complicating the analysis.

This project proposes a computer vision-based system for retinal image matching, employing a structured approach that

includes optic disc detection, vessel tree extraction, and a feature-based matching algorithm to assess image similarity. Advanced techniques such as CLAHE for preprocessing and AKAZE for feature extraction ensure precision and robustness against variations in image quality. The following sections describe the dataset, technical approach, and results, demonstrating the system's effectiveness.

## II. DATASET

For testing the proposed solution, a dataset comprising six test images and six reference images was utilized. The reference images contain the same vessel trees captured from a different perspective, resulting in translated and rotated vessel trees. Additionally, variations in intensity distribution are present, as illustrated in Figure 2. These challenges necessitate robust preprocessing and alignment techniques to achieve accurate matching.

### A. Preprocessing

For preparing the dataset, a CLAHE (Contrast Limited Adaptive Histogram Equalization) technique was applied to each image, followed by noise reduction using a Gaussian filter [3].

CLAHE is an advanced algorithm that applies linear interpolation to avoid creating artificial edges between adjacent tiles. In contrast to global equalization, this technique effectively mitigates noise amplification in the original image and enhances local contrast, preserving details in both bright and dark areas of the image that may impede the detection of optic discs [1].

The Gaussian filter used for noise reduction is of range 3 with a standard deviation of 0, ensuring that the vessel tree and optic disc details are not lost.


![Figure 1. proposed dataset](images/img1.png)
Figure 1. proposed dataset

## III. TECHNICAL APPROACH DESCRIPTION

To perform vessel tree matching, the problem was divided into three tasks:

A. Optic disc location  
B. Vessel tree extraction  
C. Vessel tree matching

The final output of the algorithm provides a numerical value between 0 and 1, indicating the similarity between two vessel trees.

### A. Optical Disk Location Tasks

To determine the position of the optic disc, it was observed that thresholding techniques were insufficient to isolate the optic disc and accurately retrieve its center and radius due to the lack of a clear distinction between the optic disc and the image background. Consequently, a template matching approach was adopted.

Given that the optic disc dimensions are relatively consistent across the images in the dataset, a circular template was generated using the cv2.circle function, inscribed within a square of variable size (default value of 167) and a customizable intensity (default set to 200/255). For each dataset image, a specific template matching method was selected to maximize accuracy. The center and radius of the optic disc were obtained from the best match provided by cv2.minMaxLoc.

### B. Vessel Tree Extraction

Once the necessary details for working with the optic disc were obtained, the next step involved extracting the vessel tree. Initially, the region containing the optic disc was isolated from the image. Subsequently, a mask was created to retain the primary details of the vessel tree. Using an inverse thresholding technique, the darker portions of the optic disc, corresponding to the vessel tree, were extracted.

To refine the mask and reduce noise, morphological erosion was applied to smooth edges and remove minor white artifacts. Finally, the cv2.bitwise_and function was employed to apply the mask and extract the vessel tree from the processed region.

![](images/img2.png)  
Figure 2. Vessel Tree extraction result

### C. Vessel Tree Matching

The dataset contains images of the same vessel tree, which may be translated, rotated, or captured under varying exposure conditions. These variations make it challenging to use template matching for vessel tree association across images. Therefore, a feature extraction-based approach was adopted to perform comparisons and calculate similarity.

Accelerated KAZE (AKAZE) was employed as the algorithm for keypoint detection and descriptor generation. AKAZE utilizes a nonlinear scale space to enhance scale invariance and feature localization. The extracted keypoints

represent characteristic points of an image that remain stable under transformations such as rotations, scale changes, or lighting variations [2].

Using the generated descriptors and keypoints, a brute-force approach with Hamming distance was applied. This method, well-suited for binary descriptors like those generated by AKAZE, matches corresponding descriptors and produces a list of paired matches. To filter these matches, a distance threshold  $(< 0.7)$  was applied to identify "good matches."

For the selected matches, homography was calculated to determine inlier points, which align well with a specific geometric model, in this case, RANSAC. The similarity score was finally computed as the ratio of inliers to total matches, providing a robust metric for vessel tree similarity.

## IV. RESULTS

The following pipeline was tested on the proposed dataset by performing, for each test image, the match of all reference images and produced the following results:

<table><tr><td></td><td>R074</td><td>R118</td><td>R142</td><td>R158</td><td>R191</td><td>R217</td></tr><tr><td>R075</td><td>0.96</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr><tr><td>R119</td><td>0</td><td>0.90</td><td>0</td><td>0</td><td>0</td><td>0</td></tr><tr><td>R143</td><td>0</td><td>0</td><td>1</td><td>0</td><td>0</td><td>0</td></tr><tr><td>R159</td><td>0</td><td>0</td><td>0</td><td>1</td><td>0</td><td>0</td></tr><tr><td>R192</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0.60</td><td>0</td></tr><tr><td>R218</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0.91</td></tr></table>

Figure 3. Results table

By looking at the table, we can understand how the proposed solution allows estimating whether two vessel trees are similar or not. In the case where the descriptors of two different vessel trees are compared, the pipeline finds no common features, returning 0 as similarity. In addition, except for the R192-R191 match (with similarity equal to  $60\%$ ), the rest of the matches have high similarity greater than  $85\%$ , underscoring the effectiveness of the method.

## V. CONCLUSIONS

The following project has allowed various computer vision algorithms to be implemented to meet the various tasks required and obtaining more than satisfactory results. However, to improve the results, even in the face of larger datasets that are heterogeneous in case of noise, intensity distribution and other factors, transformer models have been implemented to derive embeddings (a vector representation of information) that can be compared with other embeddings to derive similarity. Therefore, this solution can be expanded with this method of comparison (as a substitute for AKAZE/Hamming/Homography) only when there is a greater availability of resources, including GPUs.

## REFERENCES

[1] OpenCV documentation - Histogram Equalization: https://docs.opencv.org/4.x/d5/df/tutorial.py histogram equalization.html  
[2] OpenCV documentation - AKAZE local feature matching: https://docs.opencv.org/3.4/db/d70/tutorial_akaze_MATCHing.html  
[3] OpenCV documentation Smoothing Images: https://docs.opencv.org/4.x/d4/d13/tutorial.py-filtering.html  
[4] Torwards Data Science: Vision Transformers: https://towardsdatascience.com/vision-transformers-explained-a9d07147e4c8