use std::fs::File;
use std::io::Write;

use kira_spatial_3d::K3dMeshMeta;
use kira_spatial_3d_viewer::loader::{compute_bounding_box, load_mesh_prefix};
use tempfile::tempdir;

#[test]
fn parses_k3d_metadata_and_binary() {
    let dir = tempdir().expect("tmp");
    let prefix = dir.path().join("mesh");
    let json_path = dir.path().join("mesh.k3d.json");
    let bin_path = dir.path().join("mesh.k3d.bin");

    let positions = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let normals = vec![[0.0_f32, 0.0, 1.0]; 3];
    let indices = vec![0_u32, 1, 2];

    let mut bin = Vec::<u8>::new();
    for p in &positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for n in &normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    File::create(&bin_path)
        .expect("bin create")
        .write_all(&bin)
        .expect("bin write");

    let meta = K3dMeshMeta {
        version: "k3d-mesh-buffer/v1".to_string(),
        vertex_count: 3,
        index_count: 3,
        positions_offset: 0,
        normals_offset: 36,
        indices_offset: 72,
        positions_bytes: 36,
        normals_bytes: 36,
        indices_bytes: 12,
        index_format: "u32".to_string(),
    };
    serde_json::to_writer(File::create(&json_path).expect("json create"), &meta)
        .expect("json write");

    let mesh = load_mesh_prefix(&prefix).expect("load");
    assert_eq!(mesh.positions.len(), 3);
    assert_eq!(mesh.normals.as_ref().expect("normals").len(), 3);
    assert_eq!(mesh.indices, indices);
}

#[test]
fn bounding_box_is_correct() {
    let points = vec![[0.0, 0.0, 0.0], [2.0, -1.0, 3.0], [1.0, 1.0, -2.0]];
    let b = compute_bounding_box(&points);

    assert_eq!(b.min, [0.0, -1.0, -2.0]);
    assert_eq!(b.max, [2.0, 1.0, 3.0]);
    assert_eq!(b.center, [1.0, 0.0, 0.5]);
    assert!(b.radius.is_finite());
    assert!(b.radius > 0.0);
}

#[test]
fn bundle_loading_uses_only_current_manifest_layers() {
    use kira_spatial_3d_viewer::loader::load_polyline_layers;
    let dir = tempfile::tempdir().unwrap();
    let current = dir.path().join("polylines.level_0000-0.5.json");
    let stale = dir.path().join("polylines.level_stale.json");
    std::fs::write(&current, br#"{"level":0.5,"polylines":[]}"#).unwrap();
    std::fs::write(&stale, br#"{"level":0.9,"polylines":[]}"#).unwrap();
    let manifest = dir.path().join("run.json");
    std::fs::write(&manifest, br#"{"files":["polylines.level_0000-0.5.json"]}"#).unwrap();
    for entry in [&manifest, &current] {
        let (layers, active) = load_polyline_layers(entry).unwrap();
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[active].source, current);
    }
    let generation = dir.path().join("runs/run-new");
    std::fs::create_dir_all(&generation).unwrap();
    let published = generation.join(current.file_name().unwrap());
    std::fs::copy(&current, &published).unwrap();
    std::fs::write(
        &manifest,
        br#"{"artifact_dir":"runs/run-new","files":["polylines.level_0000-0.5.json"]}"#,
    )
    .unwrap();
    let (layers, active) = load_polyline_layers(&manifest).unwrap();
    assert_eq!(layers[active].source, published);
}

#[test]
fn run_manifest_loads_mesh_and_contours_from_one_generation() {
    use kira_spatial_3d::{BufferOptions, Mesh, write_k3d_mesh_buffer};
    use kira_spatial_3d_viewer::loader::load_run;

    let temp = tempdir().unwrap();
    let root = temp.path();
    for (name, x, level) in [("run-old", 1.0, 0.2), ("run-current", 2.0, 0.6)] {
        let path = root.join("runs").join(name);
        std::fs::create_dir_all(&path).unwrap();
        let mesh = Mesh::new(
            vec![[x, 0.0, 0.0], [x, 1.0, 0.0], [x + 1.0, 1.0, 0.0]],
            vec![[0.0, 0.0, 1.0]; 3],
            vec![0, 1, 2],
        )
        .unwrap();
        write_k3d_mesh_buffer(
            &mesh,
            path.join("mesh"),
            BufferOptions {
                write_normals: true,
            },
        )
        .unwrap();
        std::fs::write(
            path.join("polylines.level_0000.json"),
            format!(r#"{{"level":{level},"polylines":[]}}"#),
        )
        .unwrap();
    }
    let manifest = root.join("run.json");
    std::fs::write(&manifest, br#"{"artifact_dir":"runs/run-current","files":["mesh.k3d.json","mesh.k3d.bin","polylines.level_0000.json"]}"#).unwrap();
    let (mesh, layers) = load_run(&manifest).unwrap();
    assert_eq!(mesh.positions[0][0], 2.0);
    assert_eq!(layers[0].level, 0.6);
    assert!(layers[0].source.starts_with(root.join("runs/run-current")));

    // Existing files cannot substitute for a mesh omitted by the manifest.
    std::fs::write(&manifest, br#"{"artifact_dir":"runs/run-current","files":["mesh.k3d.json","polylines.level_0000.json"]}"#).unwrap();
    assert!(
        load_run(&manifest)
            .unwrap_err()
            .to_string()
            .contains("complete K3D mesh")
    );
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_kira-spatial-3d-viewer"))
        .arg("--run")
        .arg(&manifest)
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("complete K3D mesh"));
}
