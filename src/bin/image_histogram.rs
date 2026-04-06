use scivex::image::{Image, PixelFormat};
use scivex::image::histogram;

fn main() {
    println!("=== Image Histograms ===\n");

    // Create a grayscale test image with known distribution
    let width = 64;
    let height = 64;
    let mut pixels = Vec::with_capacity(width * height);

    // Left half: dark (values 20-80), Right half: bright (values 180-240)
    for y in 0..height {
        for x in 0..width {
            let val = if x < width / 2 {
                20 + ((y * 60) / height) as u8
            } else {
                180 + ((y * 60) / height) as u8
            };
            pixels.push(val);
        }
    }

    let img = Image::from_raw(pixels, width, height, PixelFormat::Gray).unwrap();
    println!("Image: {}x{}", width, height);

    // 1. Compute histogram (returns Tensor<u32>)
    let hist_tensor = histogram::histogram(&img);
    let hist = hist_tensor.as_slice();
    println!("\n--- Histogram (256 bins) ---");
    println!("  Total pixels: {}", hist.iter().map(|&x| x as usize).sum::<usize>());

    // Show distribution summary
    let dark_count: usize = hist[..128].iter().map(|&x| x as usize).sum();
    let bright_count: usize = hist[128..].iter().map(|&x| x as usize).sum();
    println!("  Dark pixels (0-127):     {}", dark_count);
    println!("  Bright pixels (128-255): {}", bright_count);

    // Find peaks
    let max_val = *hist.iter().max().unwrap();
    let peaks: Vec<(usize, u32)> = hist.iter().enumerate()
        .filter(|(_, count)| **count > max_val / 2)
        .map(|(bin, count)| (bin, *count))
        .collect();
    println!("  Peak bins (>50% of max): {}", peaks.len());
    for (bin, count) in peaks.iter().take(5) {
        println!("    Bin {}: {} pixels", bin, count);
    }

    // 2. Histogram equalization
    let equalized = histogram::equalize(&img);
    let eq_hist = histogram::histogram(&equalized);
    let eq_slice = eq_hist.as_slice();
    let eq_dark: usize = eq_slice[..128].iter().map(|&x| x as usize).sum();
    let eq_bright: usize = eq_slice[128..].iter().map(|&x| x as usize).sum();
    println!("\n--- After Equalization ---");
    println!("  Dark pixels:   {} → {}", dark_count, eq_dark);
    println!("  Bright pixels: {} → {}", bright_count, eq_bright);
}
