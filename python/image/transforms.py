"""Image Transforms — resize, flip, blur, and edge detection with pyscivex."""
import pyscivex as sv


def main():
    print("=== Image Transforms ===\n")

    # --- Create Synthetic Image ---
    print("--- Creating Synthetic Image ---")
    width, height, channels = 128, 128, 3
    # Generate pixel data (list of ints 0-255)
    pixels = []
    for y in range(height):
        for x in range(width):
            for c in range(channels):
                pixels.append((x * 7 + y * 13 + c * 37) % 256)
    img = sv.image.Image(pixels, width, height, channels)
    print(f"Original image:  {img.width}x{img.height}x{img.channels}")
    print()

    # --- Resize ---
    print("--- Resize ---")
    resized = img.resize(64, 64)
    print(f"Resized:         {resized.width}x{resized.height}x{resized.channels}")

    resized_up = img.resize(256, 256)
    print(f"Upscaled:        {resized_up.width}x{resized_up.height}x{resized_up.channels}")
    print()

    # --- Flip ---
    print("--- Flip ---")
    flipped_h = img.flip_horizontal()
    flipped_v = img.flip_vertical()
    print(f"Horiz flip:      {flipped_h.width}x{flipped_h.height}x{flipped_h.channels}")
    print(f"Vert flip:       {flipped_v.width}x{flipped_v.height}x{flipped_v.channels}")
    print()

    # --- Crop ---
    print("--- Crop ---")
    cropped = img.crop(10, 10, 80, 60)
    print(f"Cropped (10,10 80x60): {cropped.width}x{cropped.height}x{cropped.channels}")
    print()

    # --- Gaussian Blur ---
    print("--- Gaussian Blur ---")
    blurred = sv.image.gaussian_blur(img, 1.0)
    print(f"Blur (sigma=1.0): {blurred.width}x{blurred.height}x{blurred.channels}")
    blurred2 = sv.image.gaussian_blur(img, 2.0)
    print(f"Blur (sigma=2.0): {blurred2.width}x{blurred2.height}x{blurred2.channels}")
    print()

    # --- Sobel Edge Detection ---
    print("--- Sobel Edge Detection ---")
    edges = sv.image.sobel(img)
    print(f"Sobel output:    {edges.width}x{edges.height}x{edges.channels}")

    edge_data = edges.to_tensor()
    print(f"Edge min pixel:  {edge_data.min():.2f}")
    print(f"Edge max pixel:  {edge_data.max():.2f}")
    print(f"Edge mean pixel: {edge_data.mean():.2f}")
    print()

    # --- Transform Summary ---
    print("--- Transform Summary ---")
    print(f"{'Operation':<25} {'Output Size':>15}")
    print("-" * 42)
    print(f"{'Original':<25} {'128x128x3':>15}")
    print(f"{'Resize (down)':<25} {'64x64x3':>15}")
    print(f"{'Resize (up)':<25} {'256x256x3':>15}")
    print(f"{'Crop':<25} {'80x60x3':>15}")
    print(f"{'Gaussian Blur':<25} {'128x128x3':>15}")
    print(f"{'Sobel Edges':<25} {'128x128x3':>15}")


if __name__ == "__main__":
    main()
