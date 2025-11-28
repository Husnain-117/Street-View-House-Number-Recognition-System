"""
Extract Digit Images from Street View Photos
For testing the SVHN model with real images
"""

import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

def extract_digit_regions(image_path, output_dir="test_digits"):
    """
    Extract potential digit regions from a street view image
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load image: {image_path}")
        return []
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply threshold to get binary image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    digit_regions = []
    
    for i, contour in enumerate(contours):
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filter based on size (potential digits)
        if 10 < w < 100 and 15 < h < 150:
            # Aspect ratio check (digits are usually taller than wide)
            aspect_ratio = h / w
            if 0.5 < aspect_ratio < 4.0:
                # Extract region
                digit_region = img[y:y+h, x:x+w]
                
                # Convert to RGB and resize to 32x32
                digit_rgb = cv2.cvtColor(digit_region, cv2.COLOR_BGR2RGB)
                digit_pil = Image.fromarray(digit_rgb)
                digit_resized = digit_pil.resize((32, 32))
                
                # Save
                output_path = os.path.join(output_dir, f"digit_{i}.png")
                digit_resized.save(output_path)
                
                digit_regions.append({
                    'image': digit_resized,
                    'bbox': (x, y, w, h),
                    'path': output_path
                })
    
    print(f"Extracted {len(digit_regions)} potential digit regions")
    return digit_regions

def create_sample_street_images():
    """
    Create sample street view images with house numbers for testing
    """
    # Create some sample images with numbers
    sample_dir = "sample_street_images"
    os.makedirs(sample_dir, exist_ok=True)
    
    # Sample house numbers to create
    house_numbers = ["123", "456", "789", "42", "1337"]
    
    for i, number in enumerate(house_numbers):
        # Create a simple house number image
        img = Image.new('RGB', (200, 100), color='lightblue')
        
        # Add some background texture
        for _ in range(50):
            x, y = np.random.randint(0, 200), np.random.randint(0, 100)
            img.putpixel((x, y), (200, 200, 200))
        
        # Add the house number
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img)
        
        try:
            font = ImageFont.truetype("arial.ttf", 40)
        except:
            font = ImageFont.load_default()
        
        # Calculate text position
        bbox = draw.textbbox((0, 0), number, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (200 - text_width) // 2
        y = (100 - text_height) // 2
        
        # Draw text with border for visibility
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                draw.text((x+dx, y+dy), number, font=font, fill='black')
        draw.text((x, y), number, font=font, fill='white')
        
        # Save
        img.save(f"{sample_dir}/house_{number}.png")
        print(f"Created sample: house_{number}.png")
    
    return sample_dir

def main():
    print("=" * 50)
    print("DIGIT EXTRACTION FOR SVHN TESTING")
    print("=" * 50)
    
    # Create sample images first
    print("\n1. Creating sample street view images...")
    sample_dir = create_sample_street_images()
    
    print(f"\n2. Sample images created in '{sample_dir}/'")
    print("   You can use these for testing or replace with real street photos")
    
    # Process sample images
    print("\n3. Extracting digits from sample images...")
    
    sample_files = [f for f in os.listdir(sample_dir) if f.endswith('.png')]
    
    for sample_file in sample_files:
        print(f"\nProcessing {sample_file}...")
        image_path = os.path.join(sample_dir, sample_file)
        
        # Extract digits
        digits = extract_digit_regions(image_path, f"extracted_from_{sample_file[:-4]}")
        
        if digits:
            print(f"  → Extracted {len(digits)} digit regions")
            print(f"  → Saved to: extracted_from_{sample_file[:-4]}/")
        else:
            print("  → No digit regions found")
    
    print("\n" + "=" * 50)
    print("NEXT STEPS:")
    print("=" * 50)
    print("1. Open your demo: http://localhost:8507")
    print("2. Upload extracted digit images from the folders above")
    print("3. Or replace sample images with real street photos")
    print("4. Run this script again to extract digits from new photos")
    print("\nFor real street images:")
    print("- Place your street photos in 'sample_street_images/' folder")
    print("- Run: python extract_digits.py")
    print("- Upload the extracted digits to your demo")

if __name__ == "__main__":
    main()
