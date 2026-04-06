use scivex::image::{Image, PixelFormat};
use scivex::image::color::to_grayscale;
use scivex::image::morphology::{erode, dilate, StructuringElement};
use scivex::image::histogram::equalize;

fn main() {
    println!("=== Image Color & Morphology ===\n");

    // Create an RGB image
    let mut rgb_data = vec![0u8; 32 * 32 * 3];
    for y in 0..32 {
        for x in 0..32 {
            let idx = (y * 32 + x) * 3;
            rgb_data[idx] = (x * 8) as u8;      // R
            rgb_data[idx + 1] = (y * 8) as u8;  // G
            rgb_data[idx + 2] = 128;             // B
        }
    }
    let rgb_img = Image::from_raw(rgb_data, 32, 32, PixelFormat::Rgb).unwrap();
    println!("RGB image: {}x{}", rgb_img.width(), rgb_img.height());

    // Convert to grayscale
    let gray = to_grayscale(&rgb_img).unwrap();
    println!("Grayscale: {}x{}, {} channel(s)", gray.width(), gray.height(), 1);

    // Histogram equalization
    let equalized = equalize(&gray);
    println!("Equalized: {}x{}", equalized.width(), equalized.height());

    // Morphological operations
    let se = StructuringElement::Rect(3, 3);
    let eroded = erode(&gray, &se).unwrap();
    let dilated = dilate(&gray, &se).unwrap();
    println!("\nMorphology (3x3 rect structuring element):");
    println!("  Eroded:  {}x{}", eroded.width(), eroded.height());
    println!("  Dilated: {}x{}", dilated.width(), dilated.height());

    // Cross-shaped structuring element
    let se_cross = StructuringElement::Cross(1);
    let eroded_cross = erode(&gray, &se_cross).unwrap();
    println!("  Eroded (cross): {}x{}", eroded_cross.width(), eroded_cross.height());

    println!("\nDone!");
}
