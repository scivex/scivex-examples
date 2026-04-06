use scivex::image::{Image, PixelFormat};
use scivex::image::filter::{gaussian_blur, sobel, box_blur, median_filter};

fn main() {
    println!("=== Image Filters ===\n");

    // Create a 16x16 test image with an edge
    let mut pixels = vec![0.0f32; 256];
    for y in 0..16 {
        for x in 8..16 {
            pixels[y * 16 + x] = 1.0;
        }
    }
    let img = Image::from_raw(pixels, 16, 16, PixelFormat::Gray).unwrap();
    println!("Test image: 16x16, left half=0, right half=1\n");

    // Gaussian blur
    let blurred = gaussian_blur(&img, 1.0).unwrap();
    println!("Gaussian blur (sigma=1.0): {}x{}", blurred.width(), blurred.height());

    // Box blur
    let box_blurred = box_blur(&img, 1).unwrap();
    println!("Box blur (radius=1): {}x{}", box_blurred.width(), box_blurred.height());

    // Sobel edge detection
    let edges = sobel(&img).unwrap();
    println!("Sobel edges: {}x{}", edges.width(), edges.height());

    // Median filter on u8 image (median_filter requires Ord)
    let mut u8_pixels = vec![0u8; 256];
    for y in 0..16 {
        for x in 8..16 {
            u8_pixels[y * 16 + x] = 255;
        }
    }
    let u8_img = Image::from_raw(u8_pixels, 16, 16, PixelFormat::Gray).unwrap();
    let median = median_filter(&u8_img, 1).unwrap();
    println!("Median filter (radius=1): {}x{}", median.width(), median.height());

    // Check that edge is detected
    let edge_data = edges.as_slice();
    let max_edge = edge_data.iter().cloned().fold(0.0_f32, f32::max);
    println!("\nMax edge magnitude: {:.4} (edge detected at column 8)", max_edge);
}
