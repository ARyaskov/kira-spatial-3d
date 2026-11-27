use crate::types::{Error, Mesh, ScalarField, SpatialDomain};
use crate::{ComputeConfig, simd};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightmapOptions {
    pub z_scale: f32,
    pub z_offset: f32,
    pub compute: ComputeConfig,
}

impl Default for HeightmapOptions {
    fn default() -> Self {
        Self {
            z_scale: 1.0,
            z_offset: 0.0,
            compute: ComputeConfig::default(),
        }
    }
}

/// Build a heightmap mesh from a regular scalar grid in row-major order.
/// Non-finite samples mark missing data. Cells touching them have no faces.
pub fn build_heightmap_mesh(
    field: &ScalarField<'_>,
    opts: HeightmapOptions,
) -> Result<Mesh, Error> {
    field.domain.validate()?;
    if field.values.len() != field.domain.len() {
        return Err(Error::LengthMismatch {
            expected: field.domain.len(),
            got: field.values.len(),
        });
    }

    let domain = field.domain;
    let vertex_count = domain.len();
    if vertex_count > u32::MAX as usize {
        return Err(Error::IndexOverflow { vertex_count });
    }

    let heights = prepare_heights(field.values, opts)?;
    let has_missing = heights.iter().any(|height| !height.is_finite());
    let mut vertices = Vec::with_capacity(vertex_count);
    for y in 0..domain.ny {
        let yw = domain.origin_y + y as f32 * domain.step_y;
        let row_start = y * domain.nx;
        for x in 0..domain.nx {
            let height = heights[row_start + x];
            let xw = domain.origin_x + x as f32 * domain.step_x;
            vertices.push([xw, yw, finite_height(height, opts.z_offset)]);
        }
    }

    let mut normals = vec![[0.0_f32; 3]; vertex_count];
    if has_missing {
        for (index, normal) in normals.iter_mut().enumerate() {
            *normal = observed_normal(domain, &heights, index % domain.nx, index / domain.nx);
        }
    } else {
        simd::compute_normals_heightmap(
            domain.nx,
            domain.ny,
            domain.step_x,
            domain.step_y,
            &heights,
            &mut normals,
        );
    }

    let cell_count = (domain.nx - 1) * (domain.ny - 1);
    let mut indices = Vec::with_capacity(cell_count * 6);
    let nx_u32 = domain.nx as u32;
    for y in 0..(domain.ny - 1) {
        let row = y as u32 * nx_u32;
        let next_row = row + nx_u32;
        for x in 0..(domain.nx - 1) {
            let xu = x as u32;
            let a = row + xu;
            let b = a + 1;
            let c = next_row + xu;
            let d = c + 1;
            if !has_missing || cell_observed(&heights, a, b, c, d) {
                indices.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
    }

    Mesh::new(vertices, normals, indices)
}

pub(super) fn prepare_heights(values: &[f32], opts: HeightmapOptions) -> Result<Vec<f32>, Error> {
    if !opts.z_scale.is_finite() || !opts.z_offset.is_finite() {
        return Err(Error::InvalidHeightSpec {
            message: "height transform must be finite",
        });
    }
    values
        .iter()
        .copied()
        .map(|value| {
            if !value.is_finite() {
                return Ok(f32::NAN);
            }
            let height = opts.z_offset + opts.z_scale * value;
            if height.is_finite() {
                Ok(height)
            } else {
                Err(Error::InvalidHeightSpec {
                    message: "height transform overflowed",
                })
            }
        })
        .collect()
}

pub(super) fn finite_height(height: f32, fallback: f32) -> f32 {
    if height.is_finite() { height } else { fallback }
}

pub(super) fn cell_observed(heights: &[f32], a: u32, b: u32, c: u32, d: u32) -> bool {
    [a, b, c, d]
        .into_iter()
        .all(|index| heights[index as usize].is_finite())
}

pub(super) fn observed_normal(
    domain: SpatialDomain,
    heights: &[f32],
    x: usize,
    y: usize,
) -> [f32; 3] {
    let center = heights[y * domain.nx + x];
    if !center.is_finite() {
        return [0.0, 0.0, 1.0];
    }
    let h = |x: usize, y: usize| heights[y * domain.nx + x];
    let derivative = |lo: Option<f32>, hi: Option<f32>, step: f32| match (
        lo.filter(|v| v.is_finite()),
        hi.filter(|v| v.is_finite()),
    ) {
        (Some(lo), Some(hi)) => (hi - lo) / (2.0 * step),
        (Some(lo), None) => (center - lo) / step,
        (None, Some(hi)) => (hi - center) / step,
        (None, None) => 0.0,
    };
    let dx = derivative(
        x.checked_sub(1).map(|left| h(left, y)),
        (x + 1 < domain.nx).then(|| h(x + 1, y)),
        domain.step_x,
    );
    let dy = derivative(
        y.checked_sub(1).map(|upper| h(x, upper)),
        (y + 1 < domain.ny).then(|| h(x, y + 1)),
        domain.step_y,
    );
    let len = (dx * dx + dy * dy + 1.0).sqrt();
    if len.is_finite() {
        [-dx / len, -dy / len, 1.0 / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}
