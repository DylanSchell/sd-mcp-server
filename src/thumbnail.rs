//! Inline image previews for MCP tool results.
//!
//! The MCP tools return asset **URLs** for the full-resolution image, but they
//! also attach an inline `image` content block so clients that render images
//! in-terminal (like pi) can show it without the model having to fetch the URL.
//!
//! Previews keep the **full original resolution** but are re-encoded as **JPEG**
//! (webp is avoided because it can cause issues with llama.cpp backends). JPEG
//! compression keeps the base64 payload substantially smaller than a PNG at the
//! same resolution — typically a fraction of the multi-MB original.

use anyhow::{Context, Result};

/// JPEG quality for the inline preview (0-100).
pub const PREVIEW_JPEG_QUALITY: u8 = 80;

/// Produce a JPEG preview of `image_bytes` at the image's full resolution.
///
/// Returns the encoded JPEG bytes and its dimensions.
pub fn make_preview(image_bytes: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    make_preview_with(image_bytes, PREVIEW_JPEG_QUALITY)
}

/// Produce a full-resolution JPEG preview with an explicit quality.
pub fn make_preview_with(image_bytes: &[u8], quality: u8) -> Result<(Vec<u8>, u32, u32)> {
    let img = image::load_from_memory(image_bytes)
        .context("failed to decode image for preview")?;
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();

    let mut out = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    encoder
        .encode_image(&rgb)
        .context("failed to encode JPEG preview")?;
    Ok((out, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_is_jpeg() {
        use image::ImageEncoder;
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 50, 50]));
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(img.as_raw(), 64, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        let (bytes, w, h) = make_preview(&png).unwrap();
        // JPEG magic bytes.
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        // Full resolution is preserved.
        assert_eq!((w, h), (64, 64));
    }

    #[test]
    fn preview_from_generated_png() {
        // Build a real PNG in memory (the hardcoded constant above may be
        // rejected by some decoders).
        use image::ImageEncoder;
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 50, 50]));
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(img.as_raw(), 64, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        let (bytes, w, h) = make_preview(&png).unwrap();
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        assert_eq!((w, h), (64, 64));
    }

    #[test]
    fn preview_preserves_full_resolution() {
        // Build a 400x200 PNG in memory; the preview must stay 400x200.
        let img = image::RgbImage::from_pixel(400, 200, image::Rgb([10, 20, 30]));
        let mut png = Vec::new();
        use image::ImageEncoder;
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(img.as_raw(), 400, 200, image::ExtendedColorType::Rgb8)
            .unwrap();

        let (_, w, h) = make_preview(&png).unwrap();
        assert_eq!((w, h), (400, 200));
    }
}
