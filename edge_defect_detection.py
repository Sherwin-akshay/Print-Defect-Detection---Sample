import cv2
import numpy as np
from defect_detection_utils import load_images, save_result, show_results

class EdgeDefectDetector:
    def __init__(self, low_threshold=100, high_threshold=200):
        """
        Initialize Edge Defect Detector.
        
        Args:
            low_threshold: Lower threshold for Canny edge detection
            high_threshold: Higher threshold for Canny edge detection
        """
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
    
    def detect(self, image, reference):
        """
        Detect defects using edge comparison.
        
        Args:
            image: Test image
            reference: Reference image
            
        Returns:
            Binary mask of detected defects
        """
        # Convert to grayscale
        gray_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_ref = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        
        # Detect edges
        edges_img = cv2.Canny(gray_img, self.low_threshold, self.high_threshold)
        edges_ref = cv2.Canny(gray_ref, self.low_threshold, self.high_threshold)
        
        # Compare edge patterns
        edge_diff = cv2.absdiff(edges_img, edges_ref)
        
        # Connect nearby edges
        kernel = np.ones((3,3), np.uint8)
        edge_diff = cv2.dilate(edge_diff, kernel, iterations=2)
        
        # Clean up noise
        edge_diff = cv2.morphologyEx(edge_diff, cv2.MORPH_OPEN, kernel)
        
        return edge_diff > 0

def main():
    # Example usage
    reference_path = "golden_samples/golden.bmp"
    test_path = "test_images/test.bmp"
    result_path = "output/edge_defects.jpg"
    
    try:
        # Load images
        reference, test = load_images(reference_path, test_path)
        
        # Create detector
        detector = EdgeDefectDetector(low_threshold=100, high_threshold=200)
        
        # Detect defects
        print("Detecting defects using edge analysis...")
        defect_mask = detector.detect(test, reference)
        
        # Calculate defect percentage
        defect_percentage = (np.sum(defect_mask) / defect_mask.size) * 100
        print(f"Defect percentage: {defect_percentage:.2f}%")
        
        # Save and display results
        save_result(test, result_path, defect_mask)
        show_results("Edge Defect Detection", test, defect_mask)
        
        print(f"Results saved to: {result_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()