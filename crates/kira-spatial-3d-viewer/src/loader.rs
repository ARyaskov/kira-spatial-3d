use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use kira_spatial_3d::K3dMeshMeta;

use crate::ViewerError;

#[derive(Debug, Clone)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub indices: Vec<u32>,
    pub bbox: BoundingBox,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
}

#[derive(Debug, Deserialize)]
pub struct PolylineJson {
    pub level: f32,
    pub polylines: Vec<PolylineJsonItem>,
}

#[derive(Debug, Deserialize)]
pub struct PolylineJsonItem {
    pub is_closed: bool,
    pub points: Vec<[f32; 3]>,
}

#[derive(Debug, Clone)]
pub struct PolylineLayer {
    pub level: f32,
    pub points: Vec<[f32; 3]>,
    pub source: PathBuf,
}

pub fn load_mesh_prefix(prefix: &Path) -> Result<MeshData, ViewerError> {
    let json_path = with_ext(prefix, "k3d.json");
    let bin_path = with_ext(prefix, "k3d.bin");

    let meta: K3dMeshMeta = serde_json::from_slice(&fs::read(&json_path)?)?;
    validate_meta(&meta)?;

    let mut file = File::open(&bin_path)?;
    validate_layout(&meta, file.metadata()?.len())?;
    let vertex_count = meta.vertex_count as usize;
    let positions = read_vec3(&mut file, vertex_count)?;
    let normals = if meta.normals_bytes > 0 {
        Some(read_vec3(&mut file, vertex_count)?)
    } else {
        None
    };
    let mut indices: Vec<u32> = read_block(&mut file, meta.index_count as usize)?;
    for index in &mut indices {
        *index = u32::from_le(*index);
    }

    if indices
        .iter()
        .any(|&index| index as usize >= positions.len())
    {
        return Err(ViewerError::Data("invalid K3D triangle indices".to_owned()));
    }
    let bbox = compute_bounding_box(&positions);
    Ok(MeshData {
        positions,
        normals,
        indices,
        bbox,
    })
}

pub fn load_polyline_layer(path: &Path) -> Result<PolylineLayer, ViewerError> {
    let src: PolylineJson = serde_json::from_slice(&fs::read(path)?)?;
    let mut out = Vec::<[f32; 3]>::new();

    for p in &src.polylines {
        if p.points.len() < 2 {
            continue;
        }
        for w in p.points.windows(2) {
            out.push(sanitize_point(w[0]));
            out.push(sanitize_point(w[1]));
        }
        if p.is_closed {
            out.push(sanitize_point(*p.points.last().expect("len checked")));
            out.push(sanitize_point(p.points[0]));
        }
    }
    Ok(PolylineLayer {
        level: src.level,
        points: out,
        source: path.to_path_buf(),
    })
}

#[derive(Deserialize)]
struct BundleIndex {
    artifact_dir: Option<PathBuf>,
    files: Vec<String>,
}

/// Open only the explicitly selected polyline or the recorded layers of a run.
pub fn load_polyline_layers(path: &Path) -> Result<(Vec<PolylineLayer>, usize), ViewerError> {
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    let is_manifest = matches!(
        path.file_name().and_then(|name| name.to_str()),
        Some("run.json" | "index.json")
    );
    let manifest = if is_manifest {
        Some(path.to_owned())
    } else {
        ["run.json", "index.json"]
            .into_iter()
            .map(|name| directory.join(name))
            .find(|candidate| candidate.is_file())
    };
    let Some(manifest) = manifest else {
        return Ok((vec![load_polyline_layer(path)?], 0));
    };
    let (index, directory) = read_bundle_index(&manifest)?;
    let layer_paths = bundle_layers(&index, &directory)?;
    if !is_manifest
        && !layer_paths
            .iter()
            .any(|candidate| candidate.file_name() == path.file_name())
    {
        return Ok((vec![load_polyline_layer(path)?], 0));
    }
    let layers = open_layers(&layer_paths)?;
    let active = layers
        .iter()
        .position(|layer| layer.source.file_name() == path.file_name())
        .unwrap_or(0);
    Ok((layers, active))
}

/// Resolve the K3D mesh and contour layers from one manifest read.
pub fn load_run(path: &Path) -> Result<(MeshData, Vec<PolylineLayer>), ViewerError> {
    let (index, directory) = read_bundle_index(path)?;
    let mesh_prefix = ["mesh", "mesh-preview"]
        .into_iter()
        .find(|prefix| {
            ["k3d.json", "k3d.bin"].into_iter().all(|extension| {
                index
                    .files
                    .iter()
                    .any(|file| file == &format!("{prefix}.{extension}"))
            })
        })
        .ok_or_else(|| {
            ViewerError::Data("run manifest does not list a complete K3D mesh".to_owned())
        })?;
    let mesh = load_mesh_prefix(&directory.join(mesh_prefix))?;
    let layers = open_layers(&bundle_layers(&index, &directory)?)?;
    Ok((mesh, layers))
}

fn read_bundle_index(path: &Path) -> Result<(BundleIndex, PathBuf), ViewerError> {
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    let index: BundleIndex = serde_json::from_slice(&fs::read(path)?)?;
    let directory = if let Some(relative) = &index.artifact_dir {
        if relative.as_os_str().is_empty()
            || relative
                .components()
                .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            return Err(ViewerError::Data(
                "invalid artifact directory in run manifest".to_owned(),
            ));
        }
        directory.join(relative)
    } else {
        directory.to_path_buf()
    };
    Ok((index, directory))
}

fn bundle_layers(index: &BundleIndex, directory: &Path) -> Result<Vec<PathBuf>, ViewerError> {
    let mut layer_paths = Vec::new();
    for name in &index.files {
        if name.starts_with("polylines.") && name.ends_with(".json") {
            let relative = Path::new(name);
            if relative
                .file_name()
                .is_none_or(|basename| basename != relative.as_os_str())
            {
                return Err(ViewerError::Data(
                    "invalid polyline filename in run manifest".to_owned(),
                ));
            }
            layer_paths.push(directory.join(relative));
        }
    }
    Ok(layer_paths)
}

fn open_layers(layer_paths: &[PathBuf]) -> Result<Vec<PolylineLayer>, ViewerError> {
    let mut layers: Vec<_> = layer_paths
        .iter()
        .map(|path| load_polyline_layer(path))
        .collect::<Result<_, _>>()?;
    layers.sort_by(|a, b| {
        a.level
            .total_cmp(&b.level)
            .then_with(|| a.source.cmp(&b.source))
    });
    Ok(layers)
}

pub fn compute_bounding_box(points: &[[f32; 3]]) -> BoundingBox {
    if points.is_empty() {
        return BoundingBox {
            min: [0.0, 0.0, 0.0],
            max: [0.0, 0.0, 0.0],
            center: [0.0, 0.0, 0.0],
            radius: 1.0,
        };
    }

    let mut min = sanitize_point(points[0]);
    let mut max = min;
    for &p in points.iter().skip(1) {
        let p = sanitize_point(p);
        for i in 0..3 {
            if p[i] < min[i] {
                min[i] = p[i];
            }
            if p[i] > max[i] {
                max[i] = p[i];
            }
        }
    }

    let center = [
        0.5 * (min[0] + max[0]),
        0.5 * (min[1] + max[1]),
        0.5 * (min[2] + max[2]),
    ];
    let dx = max[0] - center[0];
    let dy = max[1] - center[1];
    let dz = max[2] - center[2];
    let radius = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);

    BoundingBox {
        min,
        max,
        center,
        radius,
    }
}

fn validate_meta(meta: &K3dMeshMeta) -> Result<(), ViewerError> {
    if meta.version != "k3d-mesh-buffer/v1" {
        return Err(ViewerError::Data(format!(
            "unsupported k3d version: {}",
            meta.version
        )));
    }
    if meta.index_format != "u32" {
        return Err(ViewerError::Data(format!(
            "unsupported index format: {}",
            meta.index_format
        )));
    }
    Ok(())
}

fn validate_layout(meta: &K3dMeshMeta, len: u64) -> Result<(), ViewerError> {
    let pos_end = meta
        .positions_offset
        .checked_add(meta.positions_bytes)
        .ok_or_else(|| ViewerError::Data("positions range overflow".to_string()))?;
    let nor_end = meta
        .normals_offset
        .checked_add(meta.normals_bytes)
        .ok_or_else(|| ViewerError::Data("normals range overflow".to_string()))?;
    let idx_end = meta
        .indices_offset
        .checked_add(meta.indices_bytes)
        .ok_or_else(|| ViewerError::Data("indices range overflow".to_string()))?;

    if meta.positions_offset != 0 {
        return Err(ViewerError::Data("positions_offset must be 0".to_string()));
    }
    if meta.normals_offset != pos_end {
        return Err(ViewerError::Data(
            "normals_offset does not match positions end".to_string(),
        ));
    }
    if meta.indices_offset != nor_end {
        return Err(ViewerError::Data(
            "indices_offset does not match normals end".to_string(),
        ));
    }
    if idx_end != len {
        return Err(ViewerError::Data(format!(
            "k3d size mismatch: expected {idx_end}, got {len}"
        )));
    }
    let vertex_bytes = u64::from(meta.vertex_count) * 12;
    if meta.positions_bytes != vertex_bytes
        || (meta.normals_bytes != 0 && meta.normals_bytes != vertex_bytes)
        || meta.indices_bytes != u64::from(meta.index_count) * 4
        || !meta.index_count.is_multiple_of(3)
    {
        return Err(ViewerError::Data(
            "K3D block sizes do not match vertex or triangle counts".to_owned(),
        ));
    }

    Ok(())
}

fn read_block<T: bytemuck::Pod>(file: &mut File, count: usize) -> Result<Vec<T>, ViewerError> {
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|error| ViewerError::Data(format!("cannot allocate K3D block: {error}")))?;
    output.resize(count, T::zeroed());
    file.read_exact(bytemuck::cast_slice_mut(&mut output))?;
    Ok(output)
}

fn read_vec3(file: &mut File, count: usize) -> Result<Vec<[f32; 3]>, ViewerError> {
    let mut values: Vec<[f32; 3]> = read_block(file, count)?;
    for value in values.iter_mut().flatten() {
        *value = f32::from_bits(u32::from_le(value.to_bits()));
        if !value.is_finite() {
            return Err(ViewerError::Data(
                "non-finite K3D position or normal".to_owned(),
            ));
        }
    }
    Ok(values)
}

fn with_ext(prefix: &Path, ext: &str) -> PathBuf {
    PathBuf::from(format!("{}.{}", prefix.display(), ext))
}

fn sanitize_point(mut p: [f32; 3]) -> [f32; 3] {
    for c in &mut p {
        if !c.is_finite() || *c == 0.0 {
            *c = 0.0;
        }
    }
    p
}
