import cv2
import numpy as np
from defect_detection_utils import load_images, save_result, show_results

class BlobDefectDetector:
    def __init__(self, min_area=100, max_area=10000, min_circularity=0.1):
        """
        Initialize Blob Defect Detector.
        
        Args:
            min_area: Minimum blob area to consider
            max_area: Maximum blob area to consider
            min_circularity: Minimum circularity of blobs (0-1)
        """
        # Setup blob detector parameters
        self.params = cv2.SimpleBlobDetector_Params()
        
        # Filter by area
        self.params.filterByArea = True
        self.params.minArea = min_area
        self.params.maxArea = max_area
        
        # Filter by circularity
        self.params.filterByCircularity = True
        self.params.minCircularity = min_circularity
        
        # Create detector
        self.detector = cv2.SimpleBlobDetector_create(self.params)
    
    def detect(self, image, reference):
        """
        Detect defects using blob detection.
        
        Args:
            image: Test image
            reference: Reference image
            
        Returns:
            Binary mask of detected defects
        """
        # Compute absolute difference
        diff = cv2.absdiff(image, reference)
        
        # Convert to grayscale
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        
        # Threshold the difference
        _, thresh = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)
        
        # Detect blobs
        keypoints = self.detector.detect(thresh)
        
        # Create defect mask
        defect_mask = np.zeros_like(gray_diff)
        for kp in keypoints:
            # Draw filled circle for each blob
            cv2.circle(defect_mask, 
                      (int(kp.pt[0]), int(kp.pt[1])), 
                      int(kp.size/2), 
                      255, 
                      -1)
        
        return defect_mask > 0

def main():
    # Example usage
    reference_path = "golden_samples/golden.bmp"
    test_path = "test_images/test.bmp"
    result_path = "output/blob_defects.jpg"
    
    try:
        # Load images
        reference, test = load_images(reference_path, test_path)
        
        # Create detector
        detector = BlobDefectDetector(min_area=100, max_area=10000, min_circularity=0.1)
        
        # Detect defects
        print("Detecting defects using blob analysis...")
        defect_mask = detector.detect(test, reference)
        
        # Calculate defect percentage
        defect_percentage = (np.sum(defect_mask) / defect_mask.size) * 100
        print(f"Defect percentage: {defect_percentage:.2f}%")
        
        # Save and display results
        save_result(test, result_path, defect_mask)
        show_results("Blob Defect Detection", test, defect_mask)
        
        print(f"Results saved to: {result_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()