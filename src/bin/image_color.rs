use scivex::image::{Image, PixelFormat};
use scivex::image::color;

fn main() {
    println!("=== Image Color Conversions ===\n");

    // Create a small RGB test image
    let width = 4;
    let height = 4;
    let mut pixels = Vec::new();
    // Red, Green, Blue, White rows
    let colors: Vec<[u8; 3]> = vec![
        [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255],
    ];
    for row_color in &colors {
        for _ in 0..width {
            pixels.extend_from_slice(row_color);
        }
    }

    let img = Image::from_raw(pixels, width, height, PixelFormat::Rgb).unwrap();
    println!("Original: {}x{} RGB", width, height);

    // 1. RGB → Grayscale
    let gray = color::to_grayscale(&img).unwrap();
    println!("\n--- RGB → Grayscale ---");
    println!("  Format: {:?}", gray.format());
    let gray_data = gray.as_slice();
    println!("  Row 0 (red):   {}", gray_data[0]);
    println!("  Row 1 (green): {}", gray_data[width]);
    println!("  Row 2 (blue):  {}", gray_data[width * 2]);
    println!("  Row 3 (white): {}", gray_data[width * 3]);

    // 2. Grayscale → RGB
    let rgb_back = color::to_rgb(&gray).unwrap();
    println!("\n--- Grayscale → RGB ---");
    println!("  Format: {:?}", rgb_back.format());
    let rgb_data = rgb_back.as_slice();
    println!("  First pixel RGB: ({}, {}, {})",
        rgb_data[0], rgb_data[1], rgb_data[2]);

    // 3. Invert colors
    let inverted = color::invert(&img);
    println!("\n--- Invert ---");
    let inv_data = inverted.as_slice();
    println!("  Red inverted:   ({}, {}, {})", inv_data[0], inv_data[1], inv_data[2]);
    println!("  White inverted: ({}, {}, {})",
        inv_data[(height - 1) * width * 3],
        inv_data[(height - 1) * width * 3 + 1],
        inv_data[(height - 1) * width * 3 + 2]);
}
