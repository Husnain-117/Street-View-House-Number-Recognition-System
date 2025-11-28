"""
Create Test Images for SVHN Demo
Simple version without OpenCV
"""

from PIL import Image, ImageDraw, ImageFont
import os
import random

def create_test_digits():
    """Create individual digit test images"""
    os.makedirs("test_digits", exist_ok=True)
    
    print("Creating test digit images...")
    
    for digit in range(10):
        # Create multiple variations of each digit
        for style in range(3):
            # Different backgrounds and styles
            if style == 0:
                bg_color = 'white'
                text_color = 'black'
                size = (64, 64)
            elif style == 1:
                bg_color = 'lightgray'
                text_color = 'darkblue'
                size = (48, 48)
            else:
                bg_color = 'lightblue'
                text_color = 'darkred'
                size = (56, 56)
            
            img = Image.new('RGB', size, bg_color)
            draw = ImageDraw.Draw(img)
            
            # Try different fonts
            try:
                if style == 0:
                    font = ImageFont.truetype("arial.ttf", 32)
                elif style == 1:
                    font = ImageFont.truetype("arial.ttf", 28)
                else:
                    font = ImageFont.truetype("arial.ttf", 30)
            except:
                font = ImageFont.load_default()
            
            # Center the digit
            bbox = draw.textbbox((0, 0), str(digit), font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            x = (size[0] - text_width) // 2
            y = (size[1] - text_height) // 2
            
            draw.text((x, y), str(digit), fill=text_color, font=font)
            
            # Save
            filename = f"test_digits/digit_{digit}_style_{style}.png"
            img.save(filename)
            print(f"  Created: {filename}")

def create_house_number_images():
    """Create house number images for testing"""
    os.makedirs("house_numbers", exist_ok=True)
    
    print("\nCreating house number images...")
    
    house_numbers = ["123", "456", "789", "42", "1337", "999", "101", "555"]
    
    for i, number in enumerate(house_numbers):
        # Create image
        img = Image.new('RGB', (200, 80), 'white')
        draw = ImageDraw.Draw(img)
        
        # Add some background pattern
        for _ in range(20):
            x1, y1 = random.randint(0, 200), random.randint(0, 80)
            x2, y2 = x1 + random.randint(5, 15), y1 + random.randint(5, 15)
            draw.rectangle([x1, y1, x2, y2], fill='lightgray', outline='gray')
        
        # Draw house number
        try:
            font = ImageFont.truetype("arial.ttf", 36)
        except:
            font = ImageFont.load_default()
        
        bbox = draw.textbbox((0, 0), number, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (200 - text_width) // 2
        y = (80 - text_height) // 2
        
        # Draw with shadow effect
        draw.text((x+2, y+2), number, fill='gray', font=font)
        draw.text((x, y), number, fill='black', font=font)
        
        filename = f"house_numbers/house_{number}.png"
        img.save(filename)
        print(f"  Created: {filename}")

def create_demo_instructions():
    """Create instructions for the demo"""
    instructions = """
# 🏠 SVHN Demo Testing Guide

## 📁 Test Images Created:

### 1. Individual Digits (`test_digits/` folder)
- `digit_0_style_0.png` to `digit_9_style_2.png`
- Different styles and backgrounds
- Perfect for testing individual digit recognition

### 2. House Numbers (`house_numbers/` folder)
- Complete house number images
- Shows how the model would work on real street signs
- Use these to demonstrate the full application

## 🎯 How to Test:

### For Judges Demo:
1. **Open the demo**: http://localhost:8507
2. **Click digit buttons (0-9)** for instant testing
3. **Upload test images** from the folders above
4. **Show confidence charts** and explanations

### Best Demo Flow:
1. **Start with clicking digit buttons** - shows it works instantly
2. **Upload a test digit image** - shows file upload works
3. **Show the confidence chart** - very visual and impressive
4. **Explain the sidebar stats** - 89.22% accuracy, 3.7min training
5. **Highlight the per-digit performance** - shows deep analysis

## 📊 Key Points for Judges:
- ✅ **89.22% accuracy** achieved in just 3.7 minutes
- ✅ **Real-time predictions** (~0.05s per image)
- ✅ **Professional visualization** with confidence charts
- ✅ **Detailed error analysis** per digit
- ✅ **Lightweight model** (620K parameters)

## 🔥 Impressive Features:
- Interactive testing with sample digits
- Real-time confidence visualization
- Per-digit accuracy breakdown
- Professional UI design
- Complete error analysis

## 📷 For Real Street Images:
If you have real street view photos:
1. Save them in `house_numbers/` folder
2. Upload them to the demo
3. Show how the model performs on real data
"""
    
    with open("DEMO_INSTRUCTIONS.md", "w") as f:
        f.write(instructions)
    
    print(f"\n📋 Instructions saved to: DEMO_INSTRUCTIONS.md")

def main():
    print("=" * 60)
    print("CREATING TEST IMAGES FOR SVHN DEMO")
    print("=" * 60)
    
    # Create test images
    create_test_digits()
    create_house_number_images()
    create_demo_instructions()
    
    print("\n" + "=" * 60)
    print("✅ ALL TEST IMAGES CREATED!")
    print("=" * 60)
    print("\n📁 Folders created:")
    print("  - test_digits/     (Individual digit images)")
    print("  - house_numbers/   (Complete house number images)")
    print("\n🚀 Your demo is ready at: http://localhost:8507")
    print("\n📋 Next steps:")
    print("  1. Open the demo URL")
    print("  2. Test with the created images")
    print("  3. Read DEMO_INSTRUCTIONS.md for full guide")
    print("\n🎯 For judges: Start by clicking the digit buttons!")

if __name__ == "__main__":
    main()
