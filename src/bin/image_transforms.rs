use scivex::image::{Image, PixelFormat};
use scivex::image::transform::{resize, resize_bilinear, crop, flip_horizontal, flip_vertical, rotate90, ResizeMethod};

fn main() {
    println!("=== Image Transforms ===\n");

    // Create a simple 8x8 grayscale image
    let pixels: Vec<f32> = (0..64).map(|i| i as f32 / 63.0).collect();
    let img = Image::from_raw(pixels, 8, 8, PixelFormat::Gray).unwrap();
    println!("Original: {}x{} (1 channel)", img.width(), img.height());

    // Resize (nearest neighbor)
    let resized_nn = resize(&img, 4, 4, ResizeMethod::Nearest).unwrap();
    println!("Resized (nearest):   {}x{}", resized_nn.width(), resized_nn.height());

    // Resize (bilinear)
    let resized = resize_bilinear(&img, 4, 4).unwrap();
    println!("Resized (bilinear):  {}x{}", resized.width(), resized.height());

    // Flip
    let flipped_h = flip_horizontal(&img);
    let flipped_v = flip_vertical(&img);
    println!("Flipped horizontal: {}x{}", flipped_h.width(), flipped_h.height());
    println!("Flipped vertical:   {}x{}", flipped_v.width(), flipped_v.height());

    // Rotate 90 degrees
    let rotated = rotate90(&img);
    println!("Rotated 90°: {}x{}", rotated.width(), rotated.height());

    // Crop
    let cropped = crop(&img, 2, 2, 4, 4).unwrap();
    println!("Cropped (2,2,4,4): {}x{}", cropped.width(), cropped.height());
}
