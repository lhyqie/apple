from PIL import Image
import pillow_heif
import numpy as np
import cv2
from pathlib import Path

# Register HEIF opener to support HEIC files
pillow_heif.register_heif_opener()


rows = ["lemon juice", "salt water", "honey", "water", "air"]
EXPECTED_ROWS = 5
EXPECTED_COLS = 3


def read_apple_slices(apple_name, time_lasped, output_dir='extracted_slices', debug=False):
    """
    Read individual apple slices from previously extracted images.
    
    Args:
        apple_name: Name of the apple variety
        time_lasped: Time elapsed since slicing (e.g., '30min')
        output_dir: Directory where extracted slices are stored
        debug: If True, print debug information 
    Returns:
        tuple: (extracted_slices, mask, original) or None if failed
    """
    extracted_slices = []
    
    # Convert to Path object for easier file operations
    base_path = Path(output_dir) / apple_name / time_lasped
    
    if debug:
        print(f"Looking for slices in: {base_path.absolute()}")
    
    # Read all slice images - PNG format: {row}-{treatment}-sample{col}.png
    if base_path.exists():
        for slice_file in sorted(base_path.glob("*.png")):
            # Parse metadata from filename: {row}-{treatment}-sample{col}.png
            stem = slice_file.stem  # e.g., "0-lemon juice-sample1"
            tokens = stem.split('-')
            
            if len(tokens) >= 3:
                try:
                    # Extract row from first token
                    row = int(tokens[0])
                    # Treatment is in middle tokens (may have hyphens)
                    # Sample number is in last token
                    sample_token = tokens[-1]  # "sample1", "sample2", etc.
                    col = int(sample_token[-1]) - 1  # Convert 1-indexed to 0-indexed
                    
                    # Determine treatment from row index
                    treatment = rows[row] if row < len(rows) else f"unknown_row{row}"
                    
                    slice_data = {
                        'filename': str(slice_file),
                        'row': row,
                        'col': col,
                        'treatment': treatment,
                    }
                    extracted_slices.append(slice_data)
                    
                    if debug:
                        print(f"Found slice: {slice_file.name} -> row={row}, col={col}")
                except (ValueError, IndexError) as e:
                    if debug:
                        print(f"Failed to parse {slice_file.name}: {e}")
                    continue
    else:
        if debug:
            print(f"Path does not exist: {base_path}")
    
    # For simplicity, mask and original are set to None in this function
    mask = None
    original = None
    
    return extracted_slices, mask, original


def read_apple_picture(file_path):
    """
    Read an Apple HEIC format image and return as PIL Image object.
    
    Args:
        file_path: Path to HEIC file
        
    Returns:
        PIL Image object
    """
    try:
        # Open HEIC image using PIL (requires pillow-heif)
        image = Image.open(file_path)
        return image
    except Exception as e:
        print(f"Error reading HEIC image: {e}")
        return None


def get_oxidation_percentage(apple_slice_image):
    """
    Calculate the percentage of oxidized pixels in an apple slice image.
    
    Oxidized apples appear brown due to enzymatic browning.
    This function detects brown pixels and returns the percentage,
    ignoring the background color.
    
    Args:
        apple_slice_image: PIL Image object of an apple slice
        
    Returns:
        float: Percentage of oxidized pixels (0-100)
    """
    # Convert to RGB if needed
    if apple_slice_image.mode != 'RGB':
        apple_slice_image = apple_slice_image.convert('RGB')
    
    # Convert image to numpy array
    img_array = np.array(apple_slice_image, dtype=np.float32)
    
    # Extract RGB channels
    r = img_array[:, :, 0]
    g = img_array[:, :, 1]
    b = img_array[:, :, 2]
    
    # Detect background color (greenish/brownish background)
    # Background typically has lower saturation and specific hue
    # We'll use a threshold: if all RGB values are similar and relatively low, it's background
    # Or if it has the characteristic greenish tint
    background_mask = (
        ((r < 80) & (g < 80) & (b < 80)) |  # Very dark areas (shadows/borders)
        ((np.abs(r - g) < 20) & (np.abs(g - b) < 20) & (g > r))  # Greenish background
    )
    
    # Create foreground mask (actual apple slice)
    foreground_mask = ~background_mask
    
    # Detect brown/oxidized pixels
    # Brown colors have: R > G > B, and R is relatively high
    # Oxidized apple has more red/brown tones
    brown_mask = (r > g) & (g > b) & (r > 100) & ((r - b) > 30)
    
    # Only count oxidized pixels that are on the apple (foreground)
    oxidized_mask = brown_mask & foreground_mask
    
    # Calculate percentage (only on foreground pixels)
    foreground_pixels = np.sum(foreground_mask)
    
    if foreground_pixels == 0:
        # If no foreground detected, return 0
        return 0.0
    
    oxidized_pixels = np.sum(oxidized_mask)
    oxidation_percentage = (oxidized_pixels / foreground_pixels) * 100
    
    return oxidation_percentage


def process_results(results):
    """
    Process and summarize oxidation results.
    
    Args:
        results: Dictionary with treatment as keys and list of oxidation percentages
    """
    
    for treatment, data in results.items():
        percentages = data['oxidation_percentage']
        avg_oxidation = np.mean(percentages)
        print(f'treatment:{treatment:15s}', f'average oxidation: {avg_oxidation:.2f}%')


if __name__ == '__main__':
    # apple_name = 'envy'
    # apple_name = 'grannysmith'
    apple_name = 'honeycrisp'
    
    # time_lasped = '30min'
    # time_lasped = '60min'
    # time_lasped = '120min'
    time_lasped = '720min'

    print(f'Analyzing apple slices for {apple_name} at {time_lasped}')
    results = {}
    
    # Extract apple slices from extracted_slices directory
    result = read_apple_slices(apple_name, time_lasped, output_dir='extracted_slices', debug=True)
    
    if result:
        extracted_slices, mask, original = result
        
        print(f"\nExtracted {len(extracted_slices)} apple slices:")
        print("-" * 80)
        for slice_data in extracted_slices:
            row = slice_data['row']
            col = slice_data['col']
            treatment = slice_data['treatment']
            if treatment not in results:
                results[treatment] = {
                    'row': row,
                    'col': col,
                    'oxidation_percentage': [],
                }
            oxidation_percentage = get_oxidation_percentage(Image.open(slice_data['filename']))
            results[treatment]['oxidation_percentage'].append(oxidation_percentage)

            print(f"Oxidation Percentage={oxidation_percentage:5.2f}% Position ({row}, {col}): treatment={treatment}")
        
        # Display visualization (uncomment to see)
        # cv2.imshow('Segmentation Mask', mask)
        # cv2.imshow('Original with Slices', original)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        print("-" * 80)
        process_results(results)
    else:
        print("Failed to extract slices")