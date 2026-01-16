# Image Processing Lab 1 Report

**Name:** [Your Name]  
**Date:** [Today's Date]  
**Course:** Digital Image Processing

---

## 1. Introduction
This lab implements an encoder-decoder system for digital images. It applies:
- **Spatial Resolution** (Sampling): Changing number of pixels
- **Intensity Resolution** (Quantization): Changing number of gray levels

## 2. Code Implementation

```python
"""
===========================================================
IMAGE PROCESSING LAB 1 
No OpenCV required - Uses only PIL and built-in libraries
===========================================================
"""

import numpy as np
import os
import struct
import matplotlib.pyplot as plt
from PIL import Image
import json

class ImageProcessingLab:
    def __init__(self):
        self.resolutions = [100, 200, 400, 800]
        self.bit_depths = [1, 2, 4, 8]
        self.levels = [2, 4, 16, 256]
        
    def main_menu(self):
        """Display main menu"""
        print("\n" + "="*60)
        print(" " * 20 + "IMAGE PROCESSING LAB 1")
        print(" " * 15 + "Encoder-Decoder System")
        print("="*60)
        
        while True:
            print("\n" + "-"*40)
            print("MAIN MENU")
            print("-"*40)
            print("1. Encode Image (Compress)")
            print("2. Decode Binary File")
            print("3. Test All Combinations")
            print("4. Exit Program")
            print("-"*40)
            
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == "1":
                self.encode_image()
            elif choice == "2":
                self.decode_image()
            elif choice == "3":
                self.test_all_combinations()
            elif choice == "4":
                print("\n Lab 1 Completed Successfully!")
                print("All files saved in current folder.")
                break
            else:
                print(" Invalid choice. Try again.")
    
    def encode_image(self):
        """Encode an image with selected spatial and intensity resolution"""
        print("\n" + "="*60)
        print("IMAGE ENCODER")
        print("="*60)
        
        # Create images folder if it doesn't exist
        if not os.path.exists("images"):
            os.makedirs("images")
            print("Created 'images' folder. Please add some images.")
            return
        
        # Get list of images
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend([f for f in os.listdir("images") if f.lower().endswith(ext)])
        
        if not image_files:
            print(" No images found in 'images' folder!")
            print("Please add images to the 'images' folder.")
            return
        
        # Show available images
        print("\n Available Images:")
        for i, filename in enumerate(image_files):
            print(f"   {i+1}. {filename}")
        
        # Select image
        try:
            choice = int(input("\n Select image number: "))
            if choice < 1 or choice > len(image_files):
                print("Invalid selection")
                return
            filename = image_files[choice-1]
            img_path = os.path.join("images", filename)
        except:
            print(" Invalid input")
            return
        
        print(f"\n Processing: {filename}")
        
        # Load image using PIL
        try:
            img = Image.open(img_path)
            # Convert to RGB if needed
            if img.mode != 'L':
                img = img.convert('L')  # Convert to grayscale
            img_array = np.array(img)
        except Exception as e:
            print(f" Error loading image: {e}")
            return
        
        # Show original image
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(img_array, cmap='gray')
        plt.title(f'Original\n{img_array.shape[1]}x{img_array.shape[0]}')
        plt.axis('off')
        
        # 1. Crop to square (center)
        h, w = img_array.shape
        min_dim = min(h, w)
        start_y = (h - min_dim) // 2
        start_x = (w - min_dim) // 2
        
        img_cropped = img_array[start_y:start_y+min_dim, start_x:start_x+min_dim]
        
        # 2. Select spatial resolution
        print("\n" + "-"*40)
        print("SELECT SPATIAL RESOLUTION")
        print("-"*40)
        for i, res in enumerate(self.resolutions):
            print(f"{i+1}. {res} x {res}")
        
        try:
            spatial_choice = int(input("\n Enter choice (1-4): ")) - 1
            target_size = self.resolutions[spatial_choice]
        except:
            spatial_choice = 2
            target_size = 400
            print(f" Using default: {target_size}x{target_size}")
        
        # Resize image
        img_pil = Image.fromarray(img_cropped)
        img_resized = np.array(img_pil.resize((target_size, target_size), Image.BILINEAR))
        
        # 3. Select intensity resolution
        print("\n" + "-"*40)
        print("SELECT INTENSITY RESOLUTION")
        print("-"*40)
        for i, (bits, levels) in enumerate(zip(self.bit_depths, self.levels)):
            print(f"{i+1}. {bits}-bit ({levels} gray levels)")
        
        try:
            intensity_choice = int(input("\n Enter choice (1-4): ")) - 1
            bits = self.bit_depths[intensity_choice]
            levels = self.levels[intensity_choice]
        except:
            intensity_choice = 3
            bits = 8
            levels = 256
            print(f" Using default: {bits}-bit")
        
        # 4. Quantize image
        img_quantized = self.quantize_image(img_resized, levels)
        
        # Show processed image
        plt.subplot(1, 3, 2)
        plt.imshow(img_quantized, cmap='gray')
        plt.title(f'Processed\n{target_size}x{target_size}, {bits}-bit')
        plt.axis('off')
        
        # 5. Create binary file with 4-bit header
        header_byte = (spatial_choice << 2) | intensity_choice
        
        # Create folders if needed
        if not os.path.exists("encoded"):
            os.makedirs("encoded")
        if not os.path.exists("results"):
            os.makedirs("results")
        
        # Save binary file
        base_name = os.path.splitext(filename)[0]
        bin_filename = f"{base_name}_{target_size}x{target_size}_{bits}bit.bin"
        bin_path = os.path.join("encoded", bin_filename)
        
        self.save_binary_file(bin_path, img_quantized, header_byte)
        
        # Save PNG preview
        png_filename = f"{base_name}_{target_size}x{target_size}_{bits}bit.png"
        png_path = os.path.join("results", png_filename)
        Image.fromarray(img_quantized).save(png_path)
        
        # Show histogram
        plt.subplot(1, 3, 3)
        plt.hist(img_quantized.ravel(), bins=levels, range=(0, 255), alpha=0.7)
        plt.title(f'Histogram\n{levels} levels')
        plt.xlabel('Intensity')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(os.path.join("results", f"{base_name}_analysis.png"), dpi=100)
        
        # Display results
        bin_size = os.path.getsize(bin_path)
        png_size = os.path.getsize(png_path)
        
        print("\n" + "="*60)
        print(" ENCODING COMPLETE")
        print("="*60)
        print(f" Original: {filename}")
        print(f" Binary file: {bin_filename} ({bin_size:,} bytes)")
        print(f" Preview: {png_filename} ({png_size:,} bytes)")
        print(f" Resolution: {target_size} x {target_size}")
        print(f" Bit Depth: {bits}-bit ({levels} levels)")
        print(f" Header byte: {header_byte:02X}h ({header_byte:08b}b)")
        print(f"   - Spatial index: {spatial_choice:02b}")
        print(f"   - Intensity index: {intensity_choice:02b}")
        
        # Save metadata
        metadata = {
            "original_file": filename,
            "binary_file": bin_filename,
            "resolution": [target_size, target_size],
            "bit_depth": bits,
            "levels": levels,
            "header_binary": f"{header_byte:08b}",
            "header_hex": f"{header_byte:02X}",
            "file_size_bytes": bin_size,
            "spatial_index": spatial_choice,
            "intensity_index": intensity_choice
        }
        
        meta_path = os.path.join("results", f"{base_name}_metadata.json")
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n Metadata saved: {meta_path}")
        plt.show()
    
    def quantize_image(self, image, levels):
        """Quantize image to specific number of intensity levels"""
        if levels >= 256:
            return image.astype(np.uint8)
        
        # Calculate step size
        step = 255.0 / (levels - 1)
        
        # Quantize
        quantized = np.round(image.astype(np.float32) / step) * step
        
        return np.clip(quantized, 0, 255).astype(np.uint8)
    
    def save_binary_file(self, filepath, image, header):
        """Save image in custom binary format"""
        h, w = image.shape
        
        with open(filepath, 'wb') as f:
            # Write header (1 byte)
            f.write(struct.pack('B', header))
            
            # Write dimensions (2 bytes each, unsigned short)
            f.write(struct.pack('H', h))
            f.write(struct.pack('H', w))
            
            # Write image data
            f.write(image.tobytes())
    
    def decode_image(self):
        """Decode a binary file back to image"""
        print("\n" + "="*60)
        print("IMAGE DECODER")
        print("="*60)
        
        if not os.path.exists("encoded"):
            print(" No 'encoded' folder found!")
            return
        
        # Get list of binary files
        bin_files = [f for f in os.listdir("encoded") if f.endswith('.bin')]
        
        if not bin_files:
            print(" No binary files found in 'encoded' folder")
            return
        
        print("\n Available Binary Files:")
        for i, filename in enumerate(bin_files):
            filepath = os.path.join("encoded", filename)
            size = os.path.getsize(filepath)
            print(f"   {i+1}. {filename} ({size:,} bytes)")
        
        # Select file
        try:
            choice = int(input("\n👉 Select file number: "))
            if choice < 1 or choice > len(bin_files):
                print("Invalid selection")
                return
            bin_filename = bin_files[choice-1]
            bin_path = os.path.join("encoded", bin_filename)
        except:
            print(" Invalid input")
            return
        
        print(f"\n Decoding: {bin_filename}")
        
        # Read binary file
        with open(bin_path, 'rb') as f:
            # Read header
            header = struct.unpack('B', f.read(1))[0]
            
            # Parse header
            spatial_idx = (header >> 2) & 0x03
            intensity_idx = header & 0x03
            
            # Read dimensions
            h = struct.unpack('H', f.read(2))[0]
            w = struct.unpack('H', f.read(2))[0]
            
            # Get parameters from indices
            target_size = self.resolutions[spatial_idx]
            bits = self.bit_depths[intensity_idx]
            levels = self.levels[intensity_idx]
            
            # Read image data
            total_pixels = h * w
            data = f.read(total_pixels)
            
            if len(data) != total_pixels:
                print(f" Error: Expected {total_pixels} bytes, got {len(data)}")
                return
            
            img_array = np.frombuffer(data, dtype=np.uint8).reshape((h, w))
        
        # Display decoded image
        plt.figure(figsize=(10, 4))
        
        plt.subplot(1, 2, 1)
        plt.imshow(img_array, cmap='gray')
        plt.title(f'Decoded Image\n{h}x{w}, {bits}-bit')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.hist(img_array.ravel(), bins=levels, range=(0, 255))
        plt.title(f'Histogram\n{levels} intensity levels')
        plt.xlabel('Pixel Value')
        plt.ylabel('Count')
        
        plt.tight_layout()
        
        # Save decoded image
        if not os.path.exists("decoded"):
            os.makedirs("decoded")
        
        base_name = os.path.splitext(bin_filename)[0]
        decoded_filename = f"{base_name}_decoded.png"
        decoded_path = os.path.join("decoded", decoded_filename)
        
        Image.fromarray(img_array).save(decoded_path)
        
        # Display information
        print("\n" + "="*60)
        print(" DECODING COMPLETE")
        print("="*60)
        print(f" Input: {bin_filename}")
        print(f" Output: {decoded_filename}")
        print(f" Resolution: {h} x {w}")
        print(f" Bit Depth: {bits}-bit ({levels} levels)")
        print(f" Header: {header:02X}h ({header:08b}b)")
        print(f" Spatial index: {spatial_idx}")
        print(f" Intensity index: {intensity_idx}")
        
        plt.show()
    
    def test_all_combinations(self):
        """Test all spatial and intensity resolution combinations"""
        print("\n" + "="*60)
        print("TEST ALL COMBINATIONS")
        print("="*60)
        
        # Create necessary folders
        if not os.path.exists("images"):
            os.makedirs("images")
        
        if not os.path.exists("encoded"):
            os.makedirs("encoded")
        
        if not os.path.exists("results"):
            os.makedirs("results")
        
        # Get first image
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend([f for f in os.listdir("images") if f.lower().endswith(ext)])
        
        if not image_files:
            print(" No images found in 'images' folder!")
            print("Please add an image to the 'images' folder.")
            return
        
        filename = image_files[0]
        img_path = os.path.join("images", filename)
        base_name = os.path.splitext(filename)[0]
        
        print(f"\n🔄 Testing with image: {filename}")
        
        # Load image
        try:
            img = Image.open(img_path)
            if img.mode != 'L':
                img = img.convert('L')
            img_array = np.array(img)
        except Exception as e:
            print(f" Error loading image: {e}")
            return
        
        # Crop to square
        h, w = img_array.shape
        min_dim = min(h, w)
        start_y = (h - min_dim) // 2
        start_x = (w - min_dim) // 2
        img_cropped = img_array[start_y:start_y+min_dim, start_x:start_x+min_dim]
        
        results = []
        
        print("\n Processing all combinations...")
        
        # Test all combinations
        for i, spatial in enumerate(self.resolutions):
            for j, bits in enumerate(self.bit_depths):
                levels = self.levels[j]
                
                # Resize
                img_pil = Image.fromarray(img_cropped)
                img_resized = np.array(img_pil.resize((spatial, spatial), Image.BILINEAR))
                
                # Quantize
                img_quantized = self.quantize_image(img_resized, levels)
                
                # Create header
                header = (i << 2) | j
                
                # Save binary file
                bin_filename = f"test_{spatial}x{spatial}_{bits}bit.bin"
                bin_path = os.path.join("encoded", bin_filename)
                
                self.save_binary_file(bin_path, img_quantized, header)
                
                # Save preview
                preview_filename = f"test_{spatial}x{spatial}_{bits}bit.png"
                preview_path = os.path.join("results", preview_filename)
                Image.fromarray(img_quantized).save(preview_path)
                
                # Record results
                bin_size = os.path.getsize(bin_path)
                results.append({
                    "resolution": f"{spatial}x{spatial}",
                    "bit_depth": bits,
                    "levels": levels,
                    "file_size": bin_size,
                    "binary_file": bin_filename,
                    "preview": preview_filename,
                    "header": f"{header:08b}"
                })
                
                print(f" {spatial}x{spatial}, {bits}-bit: {bin_size:,} bytes")
        
        # Save results to JSON
        results_file = os.path.join("results", "test_results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Display comparison table
        print("\n" + "="*60)
        print("COMPARISON TABLE")
        print("="*60)
        print("\nResolution  | Bit-depth | Levels | File Size (bytes)")
        print("-" * 55)
        
        for res in results:
            print(f"{res['resolution']:11} | {res['bit_depth']:9} | {res['levels']:6} | {res['file_size']:15,}")
        
        print(f"\n Results saved: {results_file}")

# Run the program
if __name__ == "__main__":
    print(" Starting Image Processing Lab 1...")
    print("This program demonstrates spatial and intensity resolution concepts.")
    print("-" * 60)
    
    # Create initial folders
    for folder in ["images", "encoded", "decoded", "results"]:
        if not os.path.exists(folder):
            os.makedirs(folder)
    
    lab = ImageProcessingLab()
    lab.main_menu()