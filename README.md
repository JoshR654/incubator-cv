# NOVA — Neonatal Optical Vision Analyzer

## Overview

NOVA is a project designed to assist neonatal care nurses, screening and providing detection information for four neonatal disorders: torticollis, jaundice, respiratory distress, and seizures. This detection information provides critical screening assistance to overworked nurses, as symptoms are first recognized by NOVA, and then nurses are alerted. These alerts are visible both on the NOVA interface and on the mobile app (which is contained within the incubator-mobile repository). NOVA physically contains 3 cameras: 1 pointed from the top edge downwards at an angle, which runs the jaundice detections; one facing from the side onto the neonate's abdomen, which is used for respiratory distress; and the last one pointing straight down from the top of the incubator, which is used for seizures and torticollis detections. 

## Contributors

- Srivibhu Piratla: Developed CAD and hardware build for Incubator. Contributed to initial neonatal disorder research
- Tech for Good: Non-Profit organization that funded NOVA project and hardware build. Assisted with CAD, initial development, and fabrication.

## Features

- Parallel camera processing — Multiple Qthread workers constantly capture and simultaneously analyze feeds from all different cameras.
- Live monitoring interface — Displays live video feeds from each camera angle and condition-specific alerts and status information. Also includes ability to batch upload images for initial testing.
- Configurable camera source — Allows user to select which camera to use for which pipelines.
- Pose estimation — Uses pretrained YOLO pose estimation model to find anatomical keypoints like knees, eyes, shoulders, etc.
- Detailed facial & hand tracking — Uses MediaPipe model to locate key regions for jaundice color analysis (fingernails, ears, etc.).
- Batch Upload — Users can upload folders of images to a certain detection algorithm to see detection results on known images.
- Manual Review — After batch uploading images, users can review each individual detection and what flagged the condition. Users can also mark false-positives.
- Batch Report — Text file automatically generated after batch upload; shows summary individual image results and user-marked false-positives.
- Mobile App — Flutter application that displays a live feed of the incubator & sends alerts about detection results to mobile phone (intended for both nurses & mothers)

## Technical Implementation

### Torticollis Monitoring

The camera feed for torticollis (the angled downwards facing camera) is fed into a YOLO pose detection model which models 17 body keypoints. The torticollis monitoring system uses 6 of these: the right and left eyes, right and left ears, and the right and left shoulders. It first calculates the shoulders as a reference angle (this is to account for the potential of the child being tilted within the incubator) using inverse trigonometry. Then, it calculates the eye and ear angles relative to the angle of the shoulders, also using inverse trigonometry. Finally, it calculates the pixel distance between each side's ear and shoulder, comparing the two. These three measured values are then compared to baseline measurements (which were calculated based on known images of neonates with torticollis). The decision for the final torticollis status is made based on whether at least two of the three measurements are above the normal range of values.

### Jaundice Monitoring

The jaundice monitoring begins with the use of a MediaPipe models to identify facial and hand landmarks. Areas of interest are then collected from these landmarks, with the following being used: The eyes, ears, and fingertips (near nails). These are all locations where bilirubin levels tend to be more concentrated. If the model finds that the area around the eyes is too dark, it assumes that an eye covering is being used and skips that reading. Then, within each area of interest, the average red, green, and blue intensities are calculated. These calculations are then converted into a normalized blue-yellow color index, with each region having its own threshold for which value constitutes an elevated bilirubin level (these values were trained based on known images of neonates with jaundice). The algorithm returns an elevated status when at least one of the regions is flagged for abnormal yellowness.    

### Respiratory Motion Monitoring

The respiratory motion monitoring starts by defining a chest region with a width and height that are 40% of the frame's sizing. This region is centered horizontally within the frame and starts halfway down the image. Every frame is then converted into grayscale, where the absolute difference between the intensities of each pixel are calculated. By then using these absolute grayscale differences, a motion centroid is calculated. Passing through exponential smoothing reduces measurement noise, and the final signal is classified based on a rolling mean and standard deviation calculation of the centroid's motion. 

### Seizure Monitoring

The seizure monitoring uses the same YOLO-labeled image as the torticollis pipeline, but uses the wrists and ankles as key anatomical landmarks. Over the course of multiple frames, the euclidian distance between the limbs current and previous positions is tracked. The average displacement of the limbs is then divided by the time elapsed between frames, and unusually high limb activity can be identified if the calculated velocity is past the threshold of 10 pixels/second.

### Desktop Interface and Mobile Integration

The desktop interface is based on a PyQt6 framework and integrates concurrent image processing, annotated live video feeds, pipeline-specific alerts, and image batch upload analysis into a single, easy-to-navigate application. The live video feeds from this python application are then sent over WebRTC to the flutter application installed on a mobile device. Firebase Cloud Messaging handles the delivery of push notifications to this same mobile device.

## Mobile Application Repository Link

https://github.com/JoshR654/incubator_mobile

## Acknowledgments

This project has not been clinically validated for medical diagnosis.
