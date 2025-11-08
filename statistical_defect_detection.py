import cv2
import numpy as np
from defect_detection_utils import load_images, save_result, show_results

class StatisticalDefectDetector:
    def __init__(self, sensitivity=2.0):
        """
        Initialize Statistical Defect Detector.
        
        Args:
            sensitivity (float): Multiplier for standard deviation threshold
                               Higher = less sensitive, Lower = more sensitive
        """
        self.sensitivity = sensitivity
    
    def detect(self, image, reference):
        """
        Detect defects using statistical analysis.
        
        Args:
            image: Test image
            reference: Reference (golden) image
            
        Returns:
            Binary mask of detected defects
        """
        # Convert to grayscale
        gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        
        # Calculate local statistics
        mean, stddev = cv2.meanStdDev(gray_ref)
        
        # Create adaptive threshold
        threshold = mean + (self.sensitivity * stddev)
        
        # Find anomalies
        diff = cv2.absdiff(gray_img, gray_ref)
        defects = diff > threshold
        
        # Clean up noise
        kernel = np.ones((3,3), np.uint8)
        defects = cv2.morphologyEx(defects.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        
        return defects

def main():
    # Example usage
    reference_path = "golden_samples/golden.bmp"
    test_path = "test_images/test.bmp"
    result_path = "output/statistical_defects.jpg"
    
    try:
        # Load images
        reference, test = load_images(reference_path, test_path)
        
        # Create detector
        detector = StatisticalDefectDetector(sensitivity=2.0)
        
        # Detect defects
        print("Detecting defects using statistical analysis...")
        defect_mask = detector.detect(test, reference)
        
        # Calculate defect percentage
        defect_percentage = (np.sum(defect_mask) / defect_mask.size) * 100
        print(f"Defect percentage: {defect_percentage:.2f}%")
        
        # Save and display results
        save_result(test, result_path, defect_mask)
        show_results("Statistical Defect Detection", test, defect_mask)
        
        print(f"Results saved to: {result_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()