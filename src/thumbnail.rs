//! Inline image thumbnails for MCP tool results.
//!
//! The MCP tools return asset **URLs** for the full-resolution image, but they
//! also attach a small inline `image` content block so clients that render
//! images in-terminal (like pi) can show a preview without the model having to
//! ingest the full base64 payload.
//!
//! Thumbnails are resized to fit a max box (default 256×256) preserving aspect
//! ratio and encoded as **JPEG** (webp is avoided because it can cause issues
//! with llama.cpp backends). This keeps the context cost of the inline preview
//! small — typically a few KB instead of the multi-MB original.

use anyhow::{Context, Result};

/// Maximum thumbnail dimension (width or height) in pixels.
pub const THUMBNAIL_MAX_DIM: u32 = 256;

/// JPEG quality for the inline thumbnail (0-100).
pub const THUMBNAIL_JPEG_QUALITY: u8 = 75;

/// Produce a JPEG thumbnail of `image_bytes` that fits within
/// `THUMBNAIL_MAX_DIM` on both axes, preserving aspect ratio.
///
/// Returns the encoded JPEG bytes and its dimensions.
pub fn make_thumbnail(image_bytes: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    make_thumbnail_with(image_bytes, THUMBNAIL_MAX_DIM, THUMBNAIL_JPEG_QUALITY)
}

/// Produce a JPEG thumbnail with explicit max dimension and quality.
pub fn make_thumbnail_with(
    image_bytes: &[u8],
    max_dim: u32,
    quality: u8,
) -> Result<(Vec<u8>, u32, u32)> {
    let img = image::load_from_memory(image_bytes)
        .context("failed to decode image for thumbnail")?;
    let thumb = img.thumbnail(max_dim, max_dim);
    let rgb = thumb.to_rgb8();
    let (width, height) = rgb.dimensions();

    let mut out = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    encoder
        .encode_image(&rgb)
        .context("failed to encode JPEG thumbnail")?;
    Ok((out, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thumbnail_is_jpeg() {
        use image::ImageEncoder;
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 50, 50]));
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(img.as_raw(), 64, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        let (bytes, w, h) = make_thumbnail(&png).unwrap();
        // JPEG magic bytes.
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        assert!(w <= THUMBNAIL_MAX_DIM && h <= THUMBNAIL_MAX_DIM);
    }

    #[test]
    fn thumbnail_from_generated_png() {
        // Build a real PNG in memory (the hardcoded constant above may be
        // rejected by some decoders).
        use image::ImageEncoder;
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 50, 50]));
        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(img.as_raw(), 64, 64, image::ExtendedColorType::Rgb8)
            .unwrap();
        let (bytes, w, h) = make_thumbnail(&png).unwrap();
        assert_eq!(&bytes[..2], &[0xff, 0xd8]);
        assert!(w <= THUMBNAIL_MAX_DIM && h <= THUMBNAIL_MAX_DIM);
    }

    #[test]
    fn thumbnail_preserves_aspect_ratio() {
        // Build a 400x200 PNG in memory.
        let img = image::RgbImage::from_pixel(400, 200, image::Rgb([10, 20, 30]));
        let mut png = Vec::new();
        use image::ImageEncoder;
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(img.as_raw(), 400, 200, image::ExtendedColorType::Rgb8)
            .unwrap();

        let (_, w, h) = make_thumbnail(&png).unwrap();
        // Fits within 256 box, ratio preserved (2:1).
        assert!(w <= THUMBNAIL_MAX_DIM && h <= THUMBNAIL_MAX_DIM);
        assert_eq!(w, 256);
        assert_eq!(h, 128);
    }
}
