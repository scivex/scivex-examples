"""Image filtering with pyscivex."""
import pyscivex as sv

# Create a test image (128x128 RGB)
w, h = 128, 128
pixels = []
for y in range(h):
    for x in range(w):
        # Gradient pattern
        r = int(x * 255 / w)
        g = int(y * 255 / h)
        b = int((x + y) * 127 / (w + h))
        pixels.extend([r, g, b])

img = sv.image.Image(pixels, w, h, 3)
print(f"Created {w}x{h} RGB image")

# Gaussian blur
blurred = sv.image.gaussian_blur(img, 1.5)
print(f"Gaussian blur (sigma=1.5): {blurred.width}x{blurred.height}")

# Sobel edge detection
edges = sv.image.sobel(img)
print(f"Sobel edges: {edges.width}x{edges.height}")

# Sharpen
sharp = sv.image.sharpen(img)
print(f"Sharpened: {sharp.width}x{sharp.height}")

# Grayscale conversion
gray = img.to_grayscale()
print(f"Grayscale: {gray.width}x{gray.height}, channels={gray.channels}")

# Invert
inv = img.invert()
print(f"Inverted: {inv.width}x{inv.height}")

# Histogram
hist = img.histogram()
print(f"Histogram: {len(hist)} bins")

# Resize
resized = img.resize(64, 64)
print(f"Resized to: {resized.width}x{resized.height}")
