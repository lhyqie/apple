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


def extract_apple_slices(apple_name, time_lasped, output_dir='extracted_slices', debug=True):
    """
    Extract individual apple slices from image using multiple detection techniques.
    
    Args:
        apple_name: Name of the apple variety
        time_lasped: Time elapsed since treatment
        output_dir: Directory to save extracted slices
        debug: Print debug information
        
    Returns:
        List of extracted slice images and their grid positions
    """
    apple_slices_image = f'Photos/{apple_name}-{time_lasped}.HEIC'
    # Read image
    pil_image = read_apple_picture(apple_slices_image)
    if pil_image is None:
        return None
    
    tokens = apple_slices_image.split('/')[-1].split('-')
    assert len(tokens) == 2, "Filename must be in format 'apple-variety_treatment.HEIC'"
    apple_name = tokens[0]
    time_lasped = tokens[1].split('.')[0]
    
    # Convert PIL to OpenCV format
    cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    if debug:
        print(f"Image shape: {cv_image.shape}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    
    # Use Otsu thresholding to find bright apple slices
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    if debug:
        print(f"Binary mask pixels: {np.count_nonzero(binary)}")
    
    # Invert if needed - apple slices should be white
    if np.count_nonzero(binary) > binary.size * 0.5:
        binary = cv2.bitwise_not(binary)
        if debug:
            print(f"  Inverted binary mask")
    
    # Apply morphological operations to separate touching objects
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Use distance transform to separate touching slices
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    
    # Threshold distance transform to find centers
    _, markers = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
    markers = np.uint8(markers)
    
    if debug:
        print(f"Binary mask pixels (after morphology): {np.count_nonzero(binary)}")
        print(f"Distance transform markers: {np.count_nonzero(markers)}")
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if debug:
        print(f"Total contours found: {len(contours)}")
    
    # Filter contours by area and circularity (apple slices are roughly circular)
    min_area = (cv_image.shape[0] * cv_image.shape[1]) / (EXPECTED_ROWS * EXPECTED_COLS * 50)
    max_area = (cv_image.shape[0] * cv_image.shape[1]) / (EXPECTED_ROWS * EXPECTED_COLS * 0.1)
    
    if debug:
        print(f"Area filter range: {min_area:.0f} - {max_area:.0f} pixels")
    
    slice_info = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area < area < max_area:
            # Check circularity: 4*pi*A / P^2 should be close to 1 for circle
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                if circularity > 0.25:  # Accept fairly circular shapes
                    x, y, w, h = cv2.boundingRect(contour)
                    slice_info.append({'x': x, 'y': y, 'w': w, 'h': h, 'center': (x + w//2, y + h//2)})
                    if debug:
                        print(f"  Found slice with area={area:.0f}, circularity={circularity:.3f}")
    
    print(f"Found {len(slice_info)} apple slices")
    
    # Cluster slices into rows based on Y coordinate
    # Sort by Y first
    slice_info.sort(key=lambda s: s['center'][1])
    
    # Group into rows by clustering nearby Y coordinates
    rows_list = []
    current_row = [slice_info[0]]
    row_threshold = (cv_image.shape[0] / EXPECTED_ROWS) * 0.4  # 40% of expected row height
    
    for i in range(1, len(slice_info)):
        # If Y coordinate is close to current row, add to current row
        if abs(slice_info[i]['center'][1] - current_row[0]['center'][1]) < row_threshold:
            current_row.append(slice_info[i])
        else:
            rows_list.append(current_row)
            current_row = [slice_info[i]]
    
    if current_row:
        rows_list.append(current_row)
    
    if debug:
        print(f"Grouped into {len(rows_list)} rows")
    
    # Sort each row by X coordinate (left to right)
    for row in rows_list:
        row.sort(key=lambda s: s['center'][0])
    
    # Assign grid positions
    slices_with_position = []
    for row_idx, row in enumerate(rows_list):
        for col_idx, info in enumerate(row):
            slices_with_position.append({
                'index': row_idx * EXPECTED_COLS + col_idx,
                'row': row_idx,
                'col': col_idx,
                'bbox': (info['x'], info['y'], info['w'], info['h'])
            })
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Extract and save slices
    extracted_slices = []
    for slice_data in slices_with_position:
        x, y, w, h = slice_data['bbox']
        slice_roi = cv_image[y:y+h, x:x+w].copy()
        
        # Find the contour for this slice to mask out areas outside the contour
        # We need to identify which contour corresponds to this slice_data
        # Get the contour that was used for this bbox
        contour_to_mask = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    if circularity > 0.25:
                        cx, cy, cw, ch = cv2.boundingRect(contour)
                        # Check if this contour matches our bbox
                        if cx == x and cy == y and cw == w and ch == h:
                            contour_to_mask = contour
                            break
        
        # Create a mask for pixels inside the contour
        if contour_to_mask is not None:
            # Create a mask with the same size as the ROI
            mask = np.zeros((h, w), dtype=np.uint8)
            # Shift the contour coordinates to be relative to the ROI
            shifted_contour = contour_to_mask - np.array([[[x, y]]])
            # Draw the contour on the mask (filled)
            cv2.drawContours(mask, [shifted_contour], 0, 255, -1)
            
            # Apply the mask to the slice ROI
            # Keep pixels inside contour, set outside to white background
            mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            # Create white background
            white_background = np.ones_like(slice_roi) * 255
            # Copy pixels inside contour from slice_roi, outside from white background
            slice_roi = np.where(mask_3channel == 255, slice_roi, white_background).astype(np.uint8)
        
        # Save slice
        import os
        dirname = f'{output_dir}/{apple_name}/{time_lasped}'
        os.makedirs(dirname, exist_ok=True)
        filename = f"{dirname}/{slice_data['row']}-{rows[slice_data['row']]}-sample{slice_data['col'] + 1}.png"
        cv2.imwrite(filename, slice_roi)
        
        extracted_slices.append({
            'row': slice_data['row'],
            'col': slice_data['col'],
            'treatment': rows[slice_data['row']] if slice_data['row'] < len(rows) else "unknown",
            'filename': filename,
            'bbox': slice_data['bbox']
        })
    
    return extracted_slices, binary, cv_image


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


if __name__ == '__main__':
    # apple_name = 'envy'
    # apple_name = 'grannysmith'
    apple_name = 'honeycrisp'
    
    # time_lasped = '30min'
    # time_lasped = '60min'
    # time_lasped = '120min'
    time_lasped = '720min'

    print(f'Splitting apple slices for {apple_name} at {time_lasped}')
    results = {}
    
    # Extract apple slices from test image
    result = extract_apple_slices(apple_name, time_lasped, output_dir='extracted_slices', debug=False)
    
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
    else:
        print("Failed to extract slices")