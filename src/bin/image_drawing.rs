use scivex::image::{Image, PixelFormat};
use scivex::image::draw::{draw_line, draw_rect, fill_rect, draw_circle};

fn main() {
    println!("=== Image Drawing Primitives ===\n");

    // Create a blank RGB image
    let mut img = Image::<u8>::new(128, 128, PixelFormat::Rgb).unwrap();
    println!("Canvas: {}x{} RGB", img.width(), img.height());

    // Draw a white rectangle outline
    draw_rect(&mut img, 10, 10, 50, 30, &[255, 255, 255]);
    println!("Drew rectangle at (10,10) size 50x30");

    // Fill a red rectangle
    fill_rect(&mut img, 70, 10, 40, 40, &[255, 0, 0]);
    println!("Filled red rectangle at (70,10) size 40x40");

    // Draw a green circle
    draw_circle(&mut img, 64, 80, 25, &[0, 255, 0]);
    println!("Drew green circle at (64,80) radius 25");

    // Draw diagonal lines
    draw_line(&mut img, 0, 0, 127, 127, &[0, 0, 255]);
    draw_line(&mut img, 127, 0, 0, 127, &[255, 255, 0]);
    println!("Drew two diagonal lines (blue and yellow)");

    // Save
    let path = "/tmp/scivex_drawing.ppm";
    scivex::image::io::save(&img, path).unwrap();
    println!("\nSaved to {}", path);
}
