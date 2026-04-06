use scivex::image::{Image, PixelFormat};
use scivex::image::morphology::{self, StructuringElement};

fn main() {
    println!("=== Image Morphology Operations ===\n");

    // Create a small binary image (white square on black background)
    let width = 16;
    let height = 16;
    let mut pixels = vec![0u8; width * height];

    // Draw a 6x6 white square in the center
    for y in 5..11 {
        for x in 5..11 {
            pixels[y * width + x] = 255;
        }
    }

    let img = Image::from_raw(pixels, width, height, PixelFormat::Gray).unwrap();
    println!("Image: {}x{}, {:?}", width, height, img.format());
    let original_white: usize = img.as_slice().iter().filter(|&&p| p > 0).count();
    println!("  White pixels: {}", original_white);

    // Structuring element: Cross with arm length 1 (3x3)
    let se = StructuringElement::Cross(1);
    println!("Structuring element: Cross(1) = 3x3");

    // 1. Erosion
    let eroded = morphology::erode(&img, &se).unwrap();
    let eroded_white: usize = eroded.as_slice().iter().filter(|&&p| p > 0).count();
    println!("\n--- Erosion ---");
    println!("  White pixels: {} → {}", original_white, eroded_white);

    // 2. Dilation
    let dilated = morphology::dilate(&img, &se).unwrap();
    let dilated_white: usize = dilated.as_slice().iter().filter(|&&p| p > 0).count();
    println!("\n--- Dilation ---");
    println!("  White pixels: {} → {}", original_white, dilated_white);

    // 3. Opening (erosion then dilation) — removes small protrusions
    let opened = morphology::opening(&img, &se).unwrap();
    let opened_white: usize = opened.as_slice().iter().filter(|&&p| p > 0).count();
    println!("\n--- Opening ---");
    println!("  White pixels: {}", opened_white);

    // 4. Closing (dilation then erosion) — fills small holes
    let closed = morphology::closing(&img, &se).unwrap();
    let closed_white: usize = closed.as_slice().iter().filter(|&&p| p > 0).count();
    println!("\n--- Closing ---");
    println!("  White pixels: {}", closed_white);
}
