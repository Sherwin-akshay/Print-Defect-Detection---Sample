import cv2
import numpy as np
from defect_detection_utils import load_images, save_result, show_results
from statistical_defect_detection import StatisticalDefectDetector
from edge_defect_detection import EdgeDefectDetector
from blob_defect_detection import BlobDefectDetector
from frequency_defect_detection import FrequencyDefectDetector

class HybridDefectDetector:
    def __init__(self, weights=None):
        """
        Initialize Hybrid Defect Detector.
        
        Args:
            weights: Dictionary of weights for each detector (must sum to 1)
                    Default: Equal weights
        """
        # Create individual detectors
        self.detectors = {
            'statistical': StatisticalDefectDetector(sensitivity=2.0),
            'edge': EdgeDefectDetector(low_threshold=100, high_threshold=200),
            'blob': BlobDefectDetector(min_area=100, max_area=10000, min_circularity=0.1),
            'frequency': FrequencyDefectDetector(threshold_multiplier=2.0)
        }
        
        # Set weights
        if weights is None:
            # Equal weights if not specified
            weight = 1.0 / len(self.detectors)
            self.weights = {name: weight for name in self.detectors.keys()}
        else:
            # Validate weights
            if sum(weights.values()) != 1.0:
                raise ValueError("Weights must sum to 1.0")
            self.weights = weights
    
    def detect(self, image, reference):
        """
        Detect defects using multiple detection methods.
        
        Args:
            image: Test image
            reference: Reference image
            
        Returns:
            Binary mask of detected defects
        """
        # Initialize combined mask
        height, width = image.shape[:2]
        combined_mask = np.zeros((height, width), dtype=np.float32)
        
        # Run each detector
        for name, detector in self.detectors.items():
            print(f"Running {name} detector...")
            mask = detector.detect(image, reference)
            combined_mask += mask.astype(np.float32) * self.weights[name]
        
        # Threshold combined result
        combined_mask = (combined_mask > 0.5).astype(np.uint8)
        
        # Clean up noise
        kernel = np.ones((3,3), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        return combined_mask > 0

def main():
    # Example usage
    reference_path = "golden_samples/golden.bmp"
    test_path = "test_images/test.bmp"
    result_path = "output/hybrid_defects.jpg"
    
    try:
        # Load images
        reference, test = load_images(reference_path, test_path)
        
        # Create detector with custom weights
        weights = {
            'statistical': 0.3,
            'edge': 0.3,
            'blob': 0.2,
            'frequency': 0.2
        }
        detector = HybridDefectDetector(weights=weights)
        
        # Detect defects
        print("Detecting defects using hybrid analysis...")
        defect_mask = detector.detect(test, reference)
        
        # Calculate defect percentage
        defect_percentage = (np.sum(defect_mask) / defect_mask.size) * 100
        print(f"Defect percentage: {defect_percentage:.2f}%")
        
        # Save and display results
        save_result(test, result_path, defect_mask)
        show_results("Hybrid Defect Detection", test, defect_mask)
        
        print(f"Results saved to: {result_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()