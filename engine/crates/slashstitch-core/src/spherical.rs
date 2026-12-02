//! Spherical panorama export: Photo Sphere geometry, GPano XMP metadata and coverage.
//!
//! An equirectangular SlashStitch canvas always spans exactly 360° × 180° (the projection
//! ignores the panorama HFOV and the canvas aspect is pinned to 2:1), and the export crop is a
//! normalized window of that canvas. A Photo Sphere export is therefore fully described by one
//! canonical integer geometry: a full sphere of `full_width × full_width/2` pixels and the
//! exported rectangle inside it. The render crop, the output size and every GPano value are
//! derived from that one geometry, so the pixels and the metadata cannot disagree.
//!
//! Orientation: without a known compass heading the rotation about the vertical axis is
//! arbitrary. The metadata therefore centres the content horizontally in the full sphere
//! (as PTGui does), which makes the content centre heading 0 in every viewer. Neither
//! `PoseHeadingDegrees` nor `InitialViewHeadingDegrees` is written: both are relative to real
//! world north, which SlashStitch does not know.

use crate::exporter::ExportOptions;
use crate::optics::{rotate_view_ray, ImageProjector};
use crate::project::{equirect_uv_to_ray, PanoramaProjection, SourceImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::path::Path;

/// Which Photo Sphere variant to write.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SphereMode {
    /// The whole 360° × 180° sphere (2:1 image, no crop).
    Full,
    /// A cropped part of the sphere, placed in its virtual full sphere by GPano metadata.
    Partial,
}

/// Request for a Photo Sphere export.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SphereExport {
    pub mode: SphereMode,
    /// Render in the level world frame, without the project's view pitch (explicit opt-in;
    /// the project itself is not changed).
    #[serde(default)]
    pub level_view: bool,
    /// The view pitch that canonicalization removed (set only by
    /// [`canonicalize_sphere_options`], never read from a request).
    #[serde(skip)]
    pub levelled_from_pitch_deg: Option<f64>,
}

impl SphereExport {
    pub fn new(mode: SphereMode, level_view: bool) -> Self {
        Self {
            mode,
            level_view,
            levelled_from_pitch_deg: None,
        }
    }
}

/// Canonical integer placement of an export inside its full equirectangular sphere.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SphereGeometry {
    /// Full sphere width in pixels (even, so `full_height = full_width / 2` is exact).
    pub full_width: u32,
    pub full_height: u32,
    /// Exported rectangle in the canvas pixel grid (where the render samples it).
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

/// Largest full sphere width accepted (a guard against degenerate crops).
const MAX_FULL_WIDTH: u32 = 1_000_000;
/// Smallest full sphere width accepted.
const MIN_FULL_WIDTH: u32 = 16;
/// JPEG baseline limit per side.
pub const JPEG_MAX_SIDE: u32 = 65_535;
/// Default initial horizontal field of view.
pub const DEFAULT_INITIAL_HFOV_DEG: f64 = 75.0;
/// Viewer aspect assumed when limiting the initial field of view to the content.
const ASSUMED_VIEWER_ASPECT: f64 = 16.0 / 9.0;

impl SphereGeometry {
    /// Normalized render crop `[left, top, right, bottom]`, exactly on the pixel grid.
    pub fn render_crop(&self) -> [f64; 4] {
        let fw = f64::from(self.full_width);
        let fh = f64::from(self.full_height);
        [
            f64::from(self.left) / fw,
            f64::from(self.top) / fh,
            f64::from(self.left + self.width) / fw,
            f64::from(self.top + self.height) / fh,
        ]
    }

    /// The export covers the whole 360° horizontally.
    pub fn wraps_horizontally(&self) -> bool {
        self.width == self.full_width
    }

    /// The export is the whole 360° × 180° sphere.
    pub fn is_full_sphere(&self) -> bool {
        self.wraps_horizontally() && self.height == self.full_height
    }

    /// Horizontal angle covered by the exported frame.
    pub fn hfov_deg(&self) -> f64 {
        360.0 * f64::from(self.width) / f64::from(self.full_width)
    }

    /// Vertical angle covered by the exported frame.
    pub fn vfov_deg(&self) -> f64 {
        180.0 * f64::from(self.height) / f64::from(self.full_height)
    }

    /// Latitude of the frame centre (degrees above the horizon).
    pub fn centre_latitude_deg(&self) -> f64 {
        let v = (f64::from(self.top) + f64::from(self.height) * 0.5) / f64::from(self.full_height);
        (0.5 - v) * 180.0
    }

    /// `CroppedAreaLeftPixels`: the content centred horizontally in the full sphere.
    pub fn metadata_left(&self) -> u32 {
        (self.full_width - self.width) / 2
    }
}

fn even_width(x: f64) -> u32 {
    ((x / 2.0).round() * 2.0).clamp(0.0, f64::from(u32::MAX)) as u32
}

/// Canonical geometry for a requested output width and a normalized canvas crop.
///
/// The full sphere width follows from the requested width and the crop's horizontal share;
/// the exported rectangle is the crop snapped to that sphere's pixel grid, so the output
/// height follows from the crop (square pixels) and the requested height is not used.
pub fn sphere_geometry(
    mode: SphereMode,
    requested_width: u32,
    crop: [f64; 4],
) -> Result<SphereGeometry, String> {
    let [l, t, r, b] = crop;
    let eps = 1e-9;
    if !crop.iter().all(|v| v.is_finite())
        || l < -eps
        || t < -eps
        || r > 1.0 + eps
        || b > 1.0 + eps
        || r - l <= 0.0
        || b - t <= 0.0
    {
        return Err("Invalid crop for a Photo Sphere export".into());
    }
    let (l, t, r, b) = (l.max(0.0), t.max(0.0), r.min(1.0), b.min(1.0));
    let cw = r - l;
    let full_width = match mode {
        SphereMode::Full => even_width(f64::from(requested_width)),
        SphereMode::Partial => even_width(f64::from(requested_width) / cw),
    };
    if full_width < MIN_FULL_WIDTH {
        return Err(format!(
            "Photo Sphere is too small: the full sphere would be {full_width} px wide"
        ));
    }
    if full_width > MAX_FULL_WIDTH {
        return Err(format!(
            "Photo Sphere crop is too narrow for this width: the full sphere would be {full_width} px wide"
        ));
    }
    let full_height = full_width / 2;
    let fw = f64::from(full_width);
    let fh = f64::from(full_height);
    let px = |v: f64, n: f64, max: u32| ((v * n).round().clamp(0.0, f64::from(max))) as u32;
    let left = px(l, fw, full_width);
    let right = px(r, fw, full_width);
    let top = px(t, fh, full_height);
    let bottom = px(b, fh, full_height);
    let geometry = SphereGeometry {
        full_width,
        full_height,
        left,
        top,
        width: right.saturating_sub(left),
        height: bottom.saturating_sub(top),
    };
    if geometry.width == 0 || geometry.height == 0 {
        return Err("The crop is empty at this export size".into());
    }
    if mode == SphereMode::Full && !geometry.is_full_sphere() {
        return Err(
            "A full 360° Photo Sphere needs the uncropped 360° × 180° canvas. Reset the crop, or choose Partial Photo Sphere for a cropped export."
                .into(),
        );
    }
    Ok(geometry)
}

fn is_jpeg_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
}

/// Validate a Photo Sphere export and rewrite its size, crop and view pitch to the canonical
/// geometry. Idempotent: canonical options map to the same geometry again.
pub fn canonicalize_sphere_options(options: &mut ExportOptions) -> Result<SphereGeometry, String> {
    let mut sphere = options.sphere.ok_or("Not a Photo Sphere export")?;
    if options.projection != PanoramaProjection::Equirectangular {
        return Err("Photo Sphere export needs the Equirectangular projection".into());
    }
    if !is_jpeg_path(&options.output_path) {
        return Err("Photo Sphere export writes JPEG: choose a .jpg file name".into());
    }
    if !options.view_pitch_deg.is_finite() || !options.view_yaw_deg.is_finite() {
        return Err("Non-finite view parameters".into());
    }
    if options.view_pitch_deg.abs() > 1e-9 {
        if !sphere.level_view {
            return Err(format!(
                "The view is pitched {:.1}° (Move Pano), which tilts the horizon of a photo sphere. Enable \"Render level\" to export without the view pitch, or set the pitch to 0.",
                options.view_pitch_deg
            ));
        }
        sphere.levelled_from_pitch_deg = Some(options.view_pitch_deg);
        options.view_pitch_deg = 0.0;
        options.sphere = Some(sphere);
    }
    let geometry = sphere_geometry(sphere.mode, options.width, options.crop)?;
    if geometry.width > JPEG_MAX_SIDE || geometry.height > JPEG_MAX_SIDE {
        return Err(format!(
            "JPEG is limited to {JPEG_MAX_SIDE} px per side; this Photo Sphere would be {} × {} px",
            geometry.width, geometry.height
        ));
    }
    options.width = geometry.width;
    options.height = geometry.height;
    options.crop = geometry.render_crop();
    Ok(geometry)
}

/// Columns of real context rendered past ±180° on each side of a 360° Photo Sphere: the
/// multi-band pyramid's own context requirement (`2^(levels+1)`, as for export strips), so
/// the blend at the seam is the blend of an endless panorama. At most half the width.
pub fn periodic_wrap_pad(geometry: &SphereGeometry, blend_width_deg: f64) -> u32 {
    let levels = crate::render::multiband_levels_for(
        f64::from(geometry.full_width) / 360.0,
        blend_width_deg,
        geometry.width,
        geometry.height,
    );
    (2u32 << levels).min(geometry.width / 2)
}

/// Seam layout for a 360° Photo Sphere (view pitch 0): the view yaw to compute the seam map
/// with, chosen so the map's own ±180° edge (where its optimisation cannot look across) runs
/// through the centre of the source nearest the horizon, where no seam is, and the `u` offset
/// that maps the export canvas onto that map (`SeamMap::periodic_u_offset`).
pub fn periodic_seam_layout(images: &[SourceImage], view_yaw_deg: f64) -> Option<(f64, f64)> {
    let centre = images
        .iter()
        .map(|im| {
            let r = crate::optics::rotation_matrix(im.yaw_deg, im.pitch_deg, im.roll_deg)
                * nalgebra::Vector3::new(0.0, 0.0, 1.0);
            (
                r.x.atan2(r.z).to_degrees(),
                r.y.clamp(-1.0, 1.0).asin().abs(),
            )
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    // The canvas edge (u = 0) looks at longitude yaw + 180°; put the map's edge on the centre.
    let seam_yaw = (centre.0 - 180.0 + 540.0).rem_euclid(360.0) - 180.0;
    let offset = ((view_yaw_deg - seam_yaw) / 360.0).rem_euclid(1.0);
    Some((seam_yaw, offset))
}

/// The GPano values written into a Photo Sphere (also reported in the export summary).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpanoValues {
    pub full_pano_width_pixels: u32,
    pub full_pano_height_pixels: u32,
    pub cropped_area_image_width_pixels: u32,
    pub cropped_area_image_height_pixels: u32,
    pub cropped_area_left_pixels: u32,
    pub cropped_area_top_pixels: u32,
    /// Initial view at the content's centre latitude (world horizon = 0).
    pub initial_view_pitch_degrees: i32,
    pub initial_horizontal_fov_degrees: f64,
    pub source_photos_count: u32,
    pub stitching_software: String,
}

pub fn gpano_values(geometry: &SphereGeometry, source_photos: usize) -> GpanoValues {
    let initial_hfov = DEFAULT_INITIAL_HFOV_DEG
        .min(geometry.hfov_deg())
        .min(geometry.vfov_deg() * ASSUMED_VIEWER_ASPECT);
    GpanoValues {
        full_pano_width_pixels: geometry.full_width,
        full_pano_height_pixels: geometry.full_height,
        cropped_area_image_width_pixels: geometry.width,
        cropped_area_image_height_pixels: geometry.height,
        cropped_area_left_pixels: geometry.metadata_left(),
        cropped_area_top_pixels: geometry.top,
        initial_view_pitch_degrees: geometry.centre_latitude_deg().round().clamp(-90.0, 90.0)
            as i32,
        initial_horizontal_fov_degrees: (initial_hfov * 10.0).round() / 10.0,
        source_photos_count: u32::try_from(source_photos).unwrap_or(u32::MAX),
        stitching_software: format!("SlashStitch {}", env!("CARGO_PKG_VERSION")),
    }
}

fn xml_attr(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if (c as u32) < 0x20 && c != '\t' && c != '\n' && c != '\r' => {}
            c => out.push(c),
        }
    }
    out
}

/// Standalone XMP packet with the Google Photo Sphere (GPano) properties.
pub fn gpano_xmp(values: &GpanoValues) -> String {
    let attrs = [
        ("UsePanoramaViewer", "True".to_string()),
        ("ProjectionType", "equirectangular".to_string()),
        (
            "FullPanoWidthPixels",
            values.full_pano_width_pixels.to_string(),
        ),
        (
            "FullPanoHeightPixels",
            values.full_pano_height_pixels.to_string(),
        ),
        (
            "CroppedAreaImageWidthPixels",
            values.cropped_area_image_width_pixels.to_string(),
        ),
        (
            "CroppedAreaImageHeightPixels",
            values.cropped_area_image_height_pixels.to_string(),
        ),
        (
            "CroppedAreaLeftPixels",
            values.cropped_area_left_pixels.to_string(),
        ),
        (
            "CroppedAreaTopPixels",
            values.cropped_area_top_pixels.to_string(),
        ),
        (
            "InitialViewPitchDegrees",
            values.initial_view_pitch_degrees.to_string(),
        ),
        (
            "InitialHorizontalFOVDegrees",
            format!("{:.1}", values.initial_horizontal_fov_degrees),
        ),
        ("SourcePhotosCount", values.source_photos_count.to_string()),
        ("StitchingSoftware", values.stitching_software.clone()),
    ];
    let mut body = String::new();
    for (name, value) in attrs {
        body.push_str(&format!("\n    GPano:{name}=\"{}\"", xml_attr(&value)));
    }
    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
         <x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n \
         <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n  \
         <rdf:Description rdf:about=\"\"\n    \
         xmlns:GPano=\"http://ns.google.com/photos/1.0/panorama/\"{body}/>\n \
         </rdf:RDF>\n</x:xmpmeta>\n<?xpacket end=\"w\"?>"
    )
}

/// Identifier that opens a standard XMP APP1 segment.
const XMP_APP1_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// Insert an XMP APP1 segment into an encoded JPEG: after SOI and the leading APP0 (JFIF) /
/// APP1 (Exif) segments, before the ICC APP2 segments and the image data.
pub fn insert_xmp_segment(jpeg: &[u8], xmp: &str) -> Result<Vec<u8>, String> {
    if jpeg.len() < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return Err("Encoded JPEG has no start-of-image marker".into());
    }
    let mut pos = 2usize;
    while pos + 4 <= jpeg.len() && jpeg[pos] == 0xFF && matches!(jpeg[pos + 1], 0xE0 | 0xE1) {
        let len = usize::from(u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]));
        if len < 2 || pos + 2 + len > jpeg.len() {
            return Err("Encoded JPEG has a malformed header segment".into());
        }
        pos += 2 + len;
    }
    let payload_len = XMP_APP1_HEADER.len() + xmp.len();
    let segment_len = u16::try_from(payload_len + 2)
        .map_err(|_| "XMP packet does not fit in one JPEG segment".to_string())?;
    let mut out = Vec::with_capacity(jpeg.len() + payload_len + 4);
    out.extend_from_slice(&jpeg[..pos]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&segment_len.to_be_bytes());
    out.extend_from_slice(XMP_APP1_HEADER);
    out.extend_from_slice(xmp.as_bytes());
    out.extend_from_slice(&jpeg[pos..]);
    Ok(out)
}

/// The XMP packets and the marker sequence of a JPEG's header (for verification and tests).
pub fn jpeg_header_segments(jpeg: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out = Vec::new();
    if jpeg.len() < 2 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        return out;
    }
    let mut pos = 2usize;
    while pos + 4 <= jpeg.len() && jpeg[pos] == 0xFF {
        let marker = jpeg[pos + 1];
        if marker == 0xDA {
            out.push((marker, Vec::new()));
            break;
        }
        let len = usize::from(u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]));
        if len < 2 || pos + 2 + len > jpeg.len() {
            break;
        }
        out.push((marker, jpeg[pos + 4..pos + 2 + len].to_vec()));
        pos += 2 + len;
    }
    out
}

/// How much of the exported frame and of the sphere actually holds image content.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct SphereCoverage {
    /// Share of the exported pixels with image content.
    pub pixel_fraction: f64,
    /// Share of the exported frame's solid angle with image content (equirect rows near the
    /// poles cover less of the sphere than rows at the horizon).
    pub frame_solid_angle_fraction: f64,
    /// Share of the whole sphere (4π sr) with image content.
    pub sphere_solid_angle_fraction: f64,
    /// Angular height of completely empty rows at the top (towards the zenith) and the bottom
    /// (towards the nadir) of the exported frame.
    pub empty_top_deg: f64,
    pub empty_bottom_deg: f64,
    /// Every exported pixel has content.
    pub complete: bool,
    /// Estimated on a reduced grid before export (true) or measured on the export (false).
    pub estimated: bool,
}

/// Coverage from per-row counts of covered samples. `counts[r]` of `row_samples` samples in
/// row `r` have content; the rows split the exported frame evenly from top to bottom.
pub fn coverage_from_rows(
    geometry: &SphereGeometry,
    counts: &[u32],
    row_samples: u32,
    estimated: bool,
) -> SphereCoverage {
    let n = counts.len().max(1) as f64;
    let fh = f64::from(geometry.full_height);
    let v_top = f64::from(geometry.top) / fh;
    let v_bottom = f64::from(geometry.top + geometry.height) / fh;
    let dlon = 2.0 * PI * f64::from(geometry.width) / f64::from(geometry.full_width);
    let samples = f64::from(row_samples.max(1));
    let (mut frame_sr, mut covered_sr, mut covered_px) = (0.0, 0.0, 0.0);
    for (r, &count) in counts.iter().enumerate() {
        let v0 = v_top + (v_bottom - v_top) * r as f64 / n;
        let v1 = v_top + (v_bottom - v_top) * (r + 1) as f64 / n;
        let band = ((0.5 - v0) * PI).sin() - ((0.5 - v1) * PI).sin();
        let share = f64::from(count.min(row_samples)) / samples;
        frame_sr += band * dlon;
        covered_sr += band * dlon * share;
        covered_px += share;
    }
    let row_deg = (v_bottom - v_top) * 180.0 / n;
    let empty_top = counts.iter().take_while(|&&c| c == 0).count();
    let empty_bottom = if empty_top == counts.len() {
        0
    } else {
        counts.iter().rev().take_while(|&&c| c == 0).count()
    };
    SphereCoverage {
        pixel_fraction: covered_px / n,
        frame_solid_angle_fraction: if frame_sr > 0.0 {
            covered_sr / frame_sr
        } else {
            0.0
        },
        sphere_solid_angle_fraction: covered_sr / (4.0 * PI),
        empty_top_deg: empty_top as f64 * row_deg,
        empty_bottom_deg: empty_bottom as f64 * row_deg,
        complete: !counts.is_empty() && counts.iter().all(|&c| c >= row_samples),
        estimated,
    }
}

/// Estimate the coverage of a Photo Sphere from the source poses alone (no pixels decoded),
/// on a grid at most `max_grid_width` samples wide, with the same view rotation as the render.
pub fn estimate_coverage(
    images: &[SourceImage],
    geometry: &SphereGeometry,
    view_yaw_deg: f64,
    view_pitch_deg: f64,
    max_grid_width: u32,
) -> SphereCoverage {
    let grid_w = geometry.width.clamp(1, max_grid_width.max(1));
    let grid_h = ((f64::from(grid_w) * f64::from(geometry.height) / f64::from(geometry.width))
        .round() as u32)
        .clamp(1, geometry.height.max(1));
    let projectors: Vec<ImageProjector> = images.iter().map(ImageProjector::new).collect();
    let [cl, ct, cr, cb] = geometry.render_crop();
    let counts: Vec<u32> = (0..grid_h)
        .into_par_iter()
        .map(|y| {
            let v = ct + (cb - ct) * (f64::from(y) + 0.5) / f64::from(grid_h);
            (0..grid_w)
                .filter(|&x| {
                    let u = cl + (cr - cl) * (f64::from(x) + 0.5) / f64::from(grid_w);
                    let ray =
                        rotate_view_ray(equirect_uv_to_ray(u, v), view_yaw_deg, view_pitch_deg);
                    projectors.iter().any(|p| p.project(ray).is_some())
                })
                .count() as u32
        })
        .collect();
    coverage_from_rows(geometry, &counts, grid_w, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom(mode: SphereMode, w: u32, crop: [f64; 4]) -> SphereGeometry {
        sphere_geometry(mode, w, crop).unwrap()
    }

    #[test]
    fn full_sphere_is_exactly_two_to_one_and_even() {
        let g = geom(SphereMode::Full, 8191, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!((g.full_width, g.full_height), (8192, 4096));
        assert_eq!((g.left, g.top, g.width, g.height), (0, 0, 8192, 4096));
        assert!(g.is_full_sphere());
        assert_eq!(g.render_crop(), [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(g.metadata_left(), 0);
    }

    #[test]
    fn full_sphere_rejects_a_crop() {
        assert!(sphere_geometry(SphereMode::Full, 8192, [0.0, 0.1, 1.0, 1.0]).is_err());
        // A crop below half a pixel still counts as uncropped.
        assert!(sphere_geometry(SphereMode::Full, 8192, [0.00001, 0.0, 1.0, 1.0]).is_ok());
    }

    #[test]
    fn partial_geometry_has_square_pixels_and_is_idempotent() {
        // The aurora example: a 180° × 90° window of a 16000 px sphere.
        let g = geom(SphereMode::Partial, 8000, [0.25, 0.25, 0.75, 0.75]);
        assert_eq!((g.full_width, g.full_height), (16000, 8000));
        assert_eq!((g.left, g.top, g.width, g.height), (4000, 2000, 8000, 4000));
        assert!((g.hfov_deg() - 180.0).abs() < 1e-12 && (g.vfov_deg() - 90.0).abs() < 1e-12);
        // Odd and uneven crops: the pixel density is the same on both axes.
        for crop in [
            [0.1234, 0.0567, 0.8765, 0.6789],
            [0.0, 0.3, 0.37, 0.41],
            [0.5, 0.0, 1.0, 1.0],
        ] {
            for w in [1001, 4096, 12345] {
                let g = geom(SphereMode::Partial, w, crop);
                assert_eq!(g.full_height * 2, g.full_width);
                // Square pixels by construction: both axes have full_width / 360 px per degree.
                let ppd_h = f64::from(g.width) / g.hfov_deg();
                let ppd_v = f64::from(g.height) / g.vfov_deg();
                assert!((ppd_h - ppd_v).abs() < 1e-9);
                // The snapped crop stays within half a pixel of the requested one.
                let snapped = g.render_crop();
                let px = [g.full_width, g.full_height, g.full_width, g.full_height];
                for i in 0..4 {
                    assert!((snapped[i] - crop[i]).abs() <= 0.5 / f64::from(px[i]) + 1e-12);
                }
                let again = geom(SphereMode::Partial, g.width, g.render_crop());
                assert_eq!(again, g, "geometry must be a fixed point");
            }
        }
    }

    #[test]
    fn metadata_centres_the_content_like_ptgui() {
        // PTGui's reference pano3: 13577 of 21790 px wide, Left 4107.
        let g = SphereGeometry {
            full_width: 21790,
            full_height: 10895,
            left: 1000,
            top: 1362,
            width: 13577,
            height: 8171,
        };
        assert_eq!(g.metadata_left(), 4106); // floor of 4106.5; PTGui rounds up, both centre it
        let full = geom(SphereMode::Full, 4096, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(full.metadata_left(), 0);
    }

    #[test]
    fn gpano_values_and_initial_view() {
        let g = geom(SphereMode::Partial, 8000, [0.25, 0.25, 0.75, 0.75]);
        let v = gpano_values(&g, 14);
        assert_eq!(v.cropped_area_left_pixels, 4000);
        assert_eq!(v.cropped_area_top_pixels, 2000);
        assert_eq!(v.initial_view_pitch_degrees, 0);
        assert_eq!(v.initial_horizontal_fov_degrees, 75.0);
        assert_eq!(v.source_photos_count, 14);
        // An aurora band high above the horizon: start at its centre, zoomed to fit it.
        let band = geom(SphereMode::Partial, 6000, [0.3, 0.1, 0.7, 0.3]);
        let v = gpano_values(&band, 5);
        assert_eq!(v.initial_view_pitch_degrees, 54); // centre row 0.2 → 54° up
        assert!((v.initial_horizontal_fov_degrees - 64.0).abs() < 0.05); // 36° × 16/9
        let full = gpano_values(&geom(SphereMode::Full, 4096, [0.0, 0.0, 1.0, 1.0]), 3);
        assert_eq!(
            (
                full.initial_view_pitch_degrees,
                full.initial_horizontal_fov_degrees
            ),
            (0, 75.0)
        );
    }

    #[test]
    fn xmp_packet_is_wellformed_and_parsable_like_pannellum() {
        let mut v = gpano_values(
            &geom(SphereMode::Partial, 8000, [0.25, 0.25, 0.75, 0.75]),
            2,
        );
        v.stitching_software = "Slash<&>\"Stitch'".into();
        let xmp = gpano_xmp(&v);
        let doc = roxmltree::Document::parse(xmp.trim_start_matches(|c| c != '<')).unwrap();
        let ns = "http://ns.google.com/photos/1.0/panorama/";
        let desc = doc
            .descendants()
            .find(|n| n.has_tag_name("Description"))
            .unwrap();
        assert_eq!(desc.attribute((ns, "FullPanoWidthPixels")), Some("16000"));
        assert_eq!(desc.attribute((ns, "CroppedAreaTopPixels")), Some("2000"));
        assert_eq!(
            desc.attribute((ns, "StitchingSoftware")),
            Some("Slash<&>\"Stitch'")
        );
        assert!(desc.attribute((ns, "PoseHeadingDegrees")).is_none());
        assert!(desc.attribute((ns, "InitialViewHeadingDegrees")).is_none());
        // Pannellum locates the packet by `<x:xmpmeta` and reads `GPano:Name="value"`.
        assert!(xmp.contains("<x:xmpmeta") && xmp.contains("</x:xmpmeta>"));
        for tag in [
            "FullPanoWidthPixels",
            "FullPanoHeightPixels",
            "CroppedAreaImageWidthPixels",
            "CroppedAreaImageHeightPixels",
            "CroppedAreaTopPixels",
        ] {
            assert_eq!(xmp.matches(&format!("GPano:{tag}=\"")).count(), 1, "{tag}");
        }
    }

    #[test]
    fn xmp_segment_goes_after_jfif_and_before_icc() {
        let mut jpeg = Vec::new();
        let rgb = vec![128u8; 16 * 8 * 3];
        {
            use image::ImageEncoder;
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90);
            enc.set_icc_profile(vec![1, 2, 3, 4]).unwrap();
            enc.write_image(&rgb, 16, 8, image::ExtendedColorType::Rgb8)
                .unwrap();
        }
        let out = insert_xmp_segment(&jpeg, "<x:xmpmeta/>").unwrap();
        let markers: Vec<u8> = jpeg_header_segments(&out).iter().map(|s| s.0).collect();
        let xmp_at = markers.iter().position(|&m| m == 0xE1).unwrap();
        assert!(markers[..xmp_at].iter().all(|&m| m == 0xE0));
        assert!(
            markers[xmp_at + 1..].contains(&0xE2),
            "ICC follows the XMP: {markers:x?}"
        );
        let seg = &jpeg_header_segments(&out)[xmp_at].1;
        assert!(seg.starts_with(XMP_APP1_HEADER) && seg.ends_with(b"<x:xmpmeta/>"));
        // Only the inserted segment differs, and the image still decodes identically.
        assert_eq!(out.len(), jpeg.len() + 4 + XMP_APP1_HEADER.len() + 12);
        let a = image::load_from_memory(&jpeg).unwrap().to_rgb8();
        let b = image::load_from_memory(&out).unwrap().to_rgb8();
        assert_eq!(a, b);
        assert!(insert_xmp_segment(b"nope", "x").is_err());
        assert!(insert_xmp_segment(&jpeg, &"x".repeat(70_000)).is_err());
    }

    use crate::blend::BandViewParams;
    use crate::color::TargetTrc;
    use crate::project::LensProjection;
    use crate::raster::Rgb16Image;
    use crate::render::{
        Interpolation, RenderInput, RenderPlan, SourceRef, DEFAULT_BLEND_WIDTH_DEG,
    };
    use image::Rgb;

    fn ring_source(id: usize, yaw: f64) -> SourceImage {
        SourceImage {
            id,
            path: String::new(),
            width: 400,
            height: 300,
            yaw_deg: yaw,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            hfov_deg: 75.0,
            lens_projection: LensProjection::Rectilinear,
            distortion: [0.0; 3],
            distortion_poly5: None,
            distortion_scale: 1.0,
        }
    }

    /// Six frames around the horizon with clearly different exposures: every seam is a
    /// visible step unless multi-band blending smooths it.
    fn ring(trc: &TargetTrc) -> (Vec<SourceImage>, Vec<Rgb16Image>) {
        let bases = [0.20f32, 0.36, 0.24, 0.42, 0.30, 0.18];
        let images = (0..6)
            .map(|i| ring_source(i, i as f64 * 60.0 - 150.0))
            .collect();
        let rasters = bases
            .iter()
            .enumerate()
            .map(|(i, &base)| {
                Rgb16Image::from_fn(400, 300, |x, y| {
                    let n = ((x * 7 + y * 13 + i as u32 * 5) % 17) as f32 / 17.0;
                    let v = base * (0.9 + 0.2 * n);
                    Rgb(trc.encode_linear_to_u16([v, v * 0.9, v * 1.1]))
                })
            })
            .collect();
        (images, rasters)
    }

    /// Render a full 360° canvas `w` px wide with `pad` columns of context on each side
    /// (cropped away again), as a 360° Photo Sphere export does.
    fn render_sphere(
        images: &[SourceImage],
        rasters: &[Rgb16Image],
        trc: &TargetTrc,
        yaw: f64,
        w: u32,
        pad: u32,
    ) -> (Vec<[f32; 3]>, Vec<bool>) {
        let h = w / 2;
        let p = f64::from(pad) / f64::from(w);
        let input = RenderInput {
            out_w: w + 2 * pad,
            out_h: h,
            projection: PanoramaProjection::Equirectangular,
            pano_hfov_deg: 360.0,
            view: BandViewParams {
                view_yaw_deg: yaw,
                crop: [-p, 0.0, 1.0 + p, 1.0],
                canvas_aspect: Some(2.0),
                ..Default::default()
            },
            images,
            sources: rasters.iter().map(|r| vec![r as SourceRef<'_>]).collect(),
            photometric: None,
            multiband: true,
            trc,
            interpolation: Interpolation::Bilinear,
            blend_width_deg: DEFAULT_BLEND_WIDTH_DEG,
            reject_transients: false,
            seams: None,
        };
        let (px, valid) = RenderPlan::new(&input)
            .render_rows(&input, 0, h, None)
            .unwrap();
        let rw = (w + 2 * pad) as usize;
        let (w, pad) = (w as usize, pad as usize);
        let crop = |row: usize, x: usize| row * rw + pad + x;
        let mut out = Vec::with_capacity(w * h as usize);
        let mut ok = Vec::with_capacity(w * h as usize);
        for row in 0..h as usize {
            for x in 0..w {
                out.push(px[crop(row, x)]);
                ok.push(valid[crop(row, x)]);
            }
        }
        (out, ok)
    }

    /// Largest difference between a render and the same sphere turned by half a turn.
    fn half_turn_difference(
        a: &[[f32; 3]],
        av: &[bool],
        b: &[[f32; 3]],
        bv: &[bool],
        w: usize,
    ) -> f32 {
        let mut worst = 0.0f32;
        for (i, (pa, oka)) in a.iter().zip(av).enumerate() {
            let (row, x) = (i / w, i % w);
            let j = row * w + (x + w / 2) % w;
            if *oka && bv[j] {
                for c in 0..3 {
                    worst = worst.max((pa[c] - b[j][c]).abs());
                }
            }
        }
        worst
    }

    #[test]
    fn periodic_rendering_has_no_seam_at_plus_minus_180() {
        let trc = TargetTrc::srgb();
        let (images, rasters) = ring(&trc);
        let w = 720u32;
        let g = sphere_geometry(SphereMode::Full, w, [0.0, 0.0, 1.0, 1.0]).unwrap();
        let pad = periodic_wrap_pad(&g, DEFAULT_BLEND_WIDTH_DEG);
        assert!(pad >= 16 && pad <= w / 2, "pad {pad}");
        // With periodic context the sphere is the same whichever direction the ±180° edge
        // faces: turning the view by 180° only shifts the image by half its width.
        let (a, av) = render_sphere(&images, &rasters, &trc, 0.0, w, pad);
        let (b, bv) = render_sphere(&images, &rasters, &trc, 180.0, w, pad);
        let periodic = half_turn_difference(&a, &av, &b, &bv, w as usize);
        // The open-edged render of the same views disagrees near its edges.
        let (c, cv) = render_sphere(&images, &rasters, &trc, 0.0, w, 0);
        let (d, dv) = render_sphere(&images, &rasters, &trc, 180.0, w, 0);
        let open = half_turn_difference(&c, &cv, &d, &dv, w as usize);
        eprintln!("half-turn difference: periodic {periodic:.5}, open edges {open:.5}");
        assert!(av.iter().filter(|v| **v).count() > (w * w / 2) as usize / 4);
        assert!(
            periodic < 2.0 / 1024.0,
            "periodic render differs by {periodic}"
        );
        assert!(
            open > 4.0 * periodic,
            "the open-edged render should show the seam: {open}"
        );
    }

    #[test]
    fn seam_layout_offset_maps_the_canvas_onto_the_rotated_map() {
        let images = vec![
            SourceImage {
                pitch_deg: 40.0,
                ..ring_source(0, 10.0)
            },
            SourceImage {
                pitch_deg: 2.0,
                ..ring_source(1, 123.0)
            },
            SourceImage {
                pitch_deg: -30.0,
                ..ring_source(2, -70.0)
            },
        ];
        let view_yaw = 37.0;
        let (seam_yaw, offset) = periodic_seam_layout(&images, view_yaw).unwrap();
        // The map's own edge looks at the centre of the source nearest the horizon.
        let edge = rotate_view_ray(equirect_uv_to_ray(0.0, 0.5), seam_yaw, 0.0);
        let centre =
            crate::optics::rotation_matrix(123.0, 2.0, 0.0) * nalgebra::Vector3::new(0.0, 0.0, 1.0);
        assert!((edge[0].atan2(edge[2]) - centre.x.atan2(centre.z)).abs() < 1e-9);
        // Every canvas direction is found at `u + offset` on the map.
        for (u, v) in [
            (0.0, 0.5),
            (0.13, 0.2),
            (0.5, 0.77),
            (0.999, 0.5),
            (0.71, 0.01),
        ] {
            let canvas = rotate_view_ray(equirect_uv_to_ray(u, v), view_yaw, 0.0);
            let map = rotate_view_ray(
                equirect_uv_to_ray((u + offset).rem_euclid(1.0), v),
                seam_yaw,
                0.0,
            );
            for k in 0..3 {
                assert!((canvas[k] - map[k]).abs() < 1e-9, "u={u} v={v}");
            }
        }
    }

    #[test]
    fn coverage_is_solid_angle_weighted() {
        let g = geom(SphereMode::Full, 360, [0.0, 0.0, 1.0, 1.0]);
        let h = g.height as usize;
        // Content only in the top quarter of the rows (latitudes 45°..90°): a quarter of the
        // pixels, but only (1 - sin 45°) / 2 ≈ 14.6 % of the sphere.
        let counts: Vec<u32> = (0..h)
            .map(|r| if r < h / 4 { g.width } else { 0 })
            .collect();
        let c = coverage_from_rows(&g, &counts, g.width, false);
        assert!((c.pixel_fraction - 0.25).abs() < 1e-12);
        let expected = (1.0 - (PI / 4.0).sin()) / 2.0;
        assert!((c.sphere_solid_angle_fraction - expected).abs() < 1e-9);
        assert!((c.frame_solid_angle_fraction - expected).abs() < 1e-9);
        assert!((c.empty_bottom_deg - 135.0).abs() < 1e-9 && c.empty_top_deg == 0.0);
        assert!(!c.complete);
        let all = coverage_from_rows(&g, &vec![g.width; h], g.width, false);
        assert!(all.complete && (all.sphere_solid_angle_fraction - 1.0).abs() < 1e-9);
        // A partial frame: full frame coverage, but only its share of the sphere.
        let p = geom(SphereMode::Partial, 180, [0.25, 0.25, 0.75, 0.75]);
        let pc = coverage_from_rows(&p, &vec![p.width; p.height as usize], p.width, false);
        assert!((pc.frame_solid_angle_fraction - 1.0).abs() < 1e-12);
        // 180° of longitude between ±45° latitude: 2π·sin 45° of 4π sr.
        assert!((pc.sphere_solid_angle_fraction - (PI / 4.0).sin() / 2.0).abs() < 1e-9);
    }
}
