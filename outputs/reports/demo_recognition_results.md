# Facial Recognition System – Demo Results

**Project:** End-to-End Facial Recognition System on LFW  
**Model:** Custom PyTorch CNN  
**Embedding size:** 128  
**Recognition threshold:** 0.6  
**Face detection:** OpenCV Haar Cascade  
**Testing date:** 25 December 2026

## 1. Same Person – Frontal Image

- Expected identity: Person1
- Actual result: Person1
- Status: Successful

## 2. Same Person – Side-Facing Image

- Expected identity: Person1
- Actual result: Person1
- Faces detected: 1
- Distance: 0.5852
- Similarity score: 70.74%
- Latency: 696.04 ms
- FPS: 1.44
- Status: Successful

## 3. Different Person – Not Enrolled

- Expected result: Unknown
- Actual result: Unknown
- Status: Successful

## Conclusion

The system successfully enrolled a person using multiple images, recognized the enrolled person in frontal and side-facing test images, and rejected a different, unenrolled person as Unknown.

These are preliminary functional demonstration results and do not represent overall model accuracy.