use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct ManifestV1 {
    pub version: String,
    pub domain: ManifestDomain,
    pub field: ManifestField,
    pub mapping: ManifestMapping,
    pub contours: Option<ManifestContours>,
    pub export: ManifestExport,
}

#[derive(Debug, Deserialize)]
pub struct ManifestDomain {
    pub nx: usize,
    pub ny: usize,
    pub origin_x: f32,
    pub origin_y: f32,
    pub step_x: f32,
    pub step_y: f32,
}

#[derive(Debug, Deserialize)]
pub struct ManifestField {
    pub name: String,
    pub format: ManifestFieldFormat,
    pub path: String,
}

/// Wire format for the on-disk field buffer.
#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ManifestFieldFormat {
    /// Tightly-packed little-endian f32, row-major.
    F32Le,
}

#[derive(Debug, Deserialize)]
pub struct ManifestMapping {
    pub mode: ManifestHeightMode,
    pub normalization: ManifestNormalization,
    pub z_scale: f32,
    pub z_offset: f32,
}

#[derive(Debug, Deserialize, Clone, Copy)]
pub enum ManifestHeightMode {
    Raw,
    Abs,
    Signed,
}

#[derive(Debug, Deserialize, Clone, Copy)]
#[serde(tag = "type")]
pub enum ManifestNormalization {
    None,
    MinMax { clip: Option<(f32, f32)> },
    RobustZ { clip_z: Option<(f32, f32)> },
    Percentile { lo: f32, hi: f32 },
}

#[derive(Debug, Deserialize)]
pub struct ManifestContours {
    pub levels: Vec<f32>,
    pub quantize_grid: f32,
}

#[derive(Debug, Deserialize)]
pub struct ManifestExport {
    pub out_dir: String,
    pub float_decimals: usize,
    pub write_obj: bool,
    pub write_ply: bool,
    #[serde(default)]
    pub write_k3d: bool,
    pub preview_bin: Option<usize>,
    pub write_polylines: bool,
    pub write_metrics: bool,
    pub write_metadata: bool,
}
