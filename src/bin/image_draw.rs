use scivex::image::{Image, PixelFormat};
use scivex::image::draw;

fn main() {
    println!("=== Image Drawing ===\n");

    // Create a blank RGB image
    let width = 100;
    let height = 100;
    let mut img = Image::<u8>::new(width, height, PixelFormat::Rgb).unwrap();

    // 1. Draw a line (uses isize coords)
    draw::draw_line(&mut img, 10, 10, 90, 90, &[255, 0, 0]);
    println!("  Drew red diagonal line (10,10)→(90,90)");

    // 2. Draw a rectangle outline
    draw::draw_rect(&mut img, 20, 20, 60, 40, &[0, 255, 0]);
    println!("  Drew green rectangle (20,20)-(60,40)");

    // 3. Draw a circle
    draw::draw_circle(&mut img, 50, 50, 30, &[0, 0, 255]);
    println!("  Drew blue circle center=(50,50) r=30");

    // 4. Fill rectangle
    draw::fill_rect(&mut img, 70, 10, 95, 35, &[255, 255, 0]);
    println!("  Filled yellow rectangle (70,10)-(95,35)");

    println!("\n  Image: {}x{} RGB", width, height);
    println!("  Total pixels: {}", width * height);

    // Verify some pixels
    let data = img.as_slice();
    let center_idx = (50 * width + 50) * 3;
    println!("  Center pixel RGB: ({}, {}, {})",
        data[center_idx], data[center_idx + 1], data[center_idx + 2]);
}
