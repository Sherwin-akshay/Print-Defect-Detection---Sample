import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from defect_detection_utils import load_images, save_result, show_results

class TextureDefectDetector:
    def __init__(self, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
        """
        Initialize Texture Defect Detector.
        
        Args:
            distances: Array of pixel pair distances for GLCM
            angles: Array of pixel pair angles for GLCM
        """
        self.distances = distances
        self.angles = angles
        
    def compute_texture_features(self, image):
        """Compute GLCM texture features."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Compute GLCM
        glcm = graycomatrix(gray, 
                           distances=self.distances,
                           angles=self.angles,
                           symmetric=True,
                           normed=True)
        
        # Calculate properties
        contrast = graycoprops(glcm, 'contrast')
        dissimilarity = graycoprops(glcm, 'dissimilarity')
        homogeneity = graycoprops(glcm, 'homogeneity')
        energy = graycoprops(glcm, 'energy')
        correlation = graycoprops(glcm, 'correlation')
        
        return {
            'contrast': contrast,
            'dissimilarity': dissimilarity,
            'homogeneity': homogeneity,
            'energy': energy,
            'correlation': correlation
        }
    
    def detect(self, image, reference, window_size=32, threshold=0.3):
        """
        Detect defects using texture analysis.
        
        Args:
            image: Test image
            reference: Reference image
            window_size: Size of sliding window
            threshold: Difference threshold for defect detection
            
        Returns:
            Binary mask of detected defects
        """
        height, width = image.shape[:2]
        defect_mask = np.zeros((height, width), dtype=np.uint8)
        
        # Slide window across image
        for y in range(0, height - window_size + 1, window_size//2):
            for x in range(0, width - window_size + 1, window_size//2):
                # Extract windows
                window_test = image[y:y+window_size, x:x+window_size]
                window_ref = reference[y:y+window_size, x:x+window_size]
                
                # Compute texture features
                features_test = self.compute_texture_features(window_test)
                features_ref = self.compute_texture_features(window_ref)
                
                # Compare features
                diff = np.mean([
                    np.abs(features_test[k] - features_ref[k])
                    for k in features_test.keys()
                ])
                
                # Mark defects
                if diff > threshold:
                    defect_mask[y:y+window_size, x:x+window_size] = 255
        
        # Clean up noise
        kernel = np.ones((5,5), np.uint8)
        defect_mask = cv2.morphologyEx(defect_mask, cv2.MORPH_OPEN, kernel)
        
        return defect_mask > 0

def main():
    # Example usage
    reference_path = "golden_samples/golden.bmp"
    test_path = "test_images/test.bmp"
    result_path = "output/texture_defects.jpg"
    
    try:
        # Load images
        reference, test = load_images(reference_path, test_path)
        
        # Create detector
        detector = TextureDefectDetector()
        
        # Detect defects
        print("Detecting defects using texture analysis...")
        defect_mask = detector.detect(test, reference)
        
        # Calculate defect percentage
        defect_percentage = (np.sum(defect_mask) / defect_mask.size) * 100
        print(f"Defect percentage: {defect_percentage:.2f}%")
        
        # Save and display results
        save_result(test, result_path, defect_mask)
        show_results("Texture Defect Detection", test, defect_mask)
        
        print(f"Results saved to: {result_path}")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()