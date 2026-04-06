use scivex::image::{Image, PixelFormat};
use scivex::image::segment;

fn main() {
    println!("=== Image Segmentation ===\n");

    // Create a binary-like image with distinct regions
    let width = 16;
    let height = 16;
    let mut pixels = vec![0u8; width * height];

    // Region 1: top-left block
    for y in 1..6 {
        for x in 1..6 {
            pixels[y * width + x] = 200;
        }
    }

    // Region 2: bottom-right block
    for y in 10..15 {
        for x in 10..15 {
            pixels[y * width + x] = 200;
        }
    }

    // Region 3: small spot
    for y in 3..5 {
        for x in 10..12 {
            pixels[y * width + x] = 200;
        }
    }

    let img = Image::from_raw(pixels, width, height, PixelFormat::Gray).unwrap();
    println!("Image: {}x{} with 3 white regions", width, height);

    // 1. Connected components
    let (labels, n_components) = segment::connected_components(&img, 100).unwrap();
    println!("\n--- Connected Components (threshold=100) ---");
    println!("  Components found: {}", n_components);

    // Count pixels per component
    let label_data = labels.as_slice();
    let mut counts = std::collections::HashMap::new();
    for &label in label_data {
        *counts.entry(label).or_insert(0usize) += 1;
    }
    let mut sorted: Vec<_> = counts.iter().collect();
    sorted.sort_by_key(|&(label, _)| *label);
    for (label, count) in &sorted {
        println!("    Label {}: {} pixels", label, count);
    }

    // 2. Region growing from seeds
    let seeds = vec![(3, 3), (12, 12)]; // Inside regions 1 and 2
    let grown = segment::region_growing(&img, &seeds, 50).unwrap();
    let grown_white: usize = grown.as_slice().iter().filter(|&&p| p > 0).count();
    println!("\n--- Region Growing (2 seeds, tolerance=50) ---");
    println!("  Seeds: {:?}", seeds);
    println!("  Grown pixels: {}", grown_white);
}
