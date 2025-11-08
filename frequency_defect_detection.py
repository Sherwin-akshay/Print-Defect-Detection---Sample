import cv2
import numpy as np
from defect_detection_utils import load_images, save_result, show_results

class FrequencyDefectDetector:
    def __init__(self, threshold_multiplier=2.0):
        """
        Initialize Frequency Domain Defect Detector.
        
        Args:
            threshold_multiplier: Multiplier for frequency difference threshold
        """
        self.threshold_multiplier = threshold_multiplier
    
    def compute_frequency_features(self, image):
        """Compute frequency domain features."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        
        # Compute magnitude spectrum
        magnitude = 20 * np.log(np.abs(fshift) + 1)
        
        return magnitude
    
    def detect(self, image, reference):
        """
        Detect defects using frequency domain analysis.
        
        Args:
            image: Test image
            reference: Reference image
            
        Returns:
            Binary mask of detected defects
        """
        # Compute frequency features
        freq_img = self.compute_frequency_features(image)
        freq_ref = self.compute_frequency_features(reference)
        
        # Compare frequency patterns
        freq_diff = np.abs(freq_img - freq_ref)
        
        # Compute threshold
        threshold = np.mean(freq_diff) + (self.threshold_multiplier * np.std(freq_diff))
        
        # Create defect mask
        defect_mask = freq_diff > threshold
        
        # Convert back to spatial domain
        defect_mask = defect_mask.astype(np.float32)
        defect_mask = np.fft.ifftshift(defect_mask)
        defect_mask = np.abs(np.fft.ifft2(defect_mask))
        
        # Normalize and threshold
        defect_mask = cv2.normalize(defect_mask, None, 0, 255, cv2.NORM_MINMAX)
        _, defect_mask = cv2.threshold(defect_mask.astype(np.uint8), 
                                     0, 255, cv2.THRESH_OTSU)
        
        # Clean up noise
        kernel = np.ones((3,3), np.uint8)
        defect_mask = cv2.morphologyEx(defect_mask, cv2.MORPH_OPEN, kernel)
        
        return defect_mask > 0

def main():
    # Example usage
    reference_path = "golden_samples/golden.bmp"
    test_path = "test_images/test.bmp"
    result_path = "output/frequency_defects.jpg"
    
    try:
        # Load images
        reference, test = load_images(reference_path, test_path)
        
        # Create detector
        detector = FrequencyDefectDetector(threshold_multiplier=2.0)
        
        # Detect defects
        print("Detecting defects using frequency analysis...")
        defect_mask = detector.detect(test, reference)
        
        # Calculate defect percentage
        defect_percentage = (np.sum(defect_mask) / defect_mask.size) * 100
        print(f"Defect percentage: {defect_percentage:.2f}%")
        
        # Save and display results
        save_result(test, result_path, defect_mask)
        show_results("Frequency Domain Defect Detection", test, defect_mask)
        
        print(f"Results saved to: {result_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()