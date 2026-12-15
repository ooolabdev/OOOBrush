use brush_render::{gaussian_splats::Splats, packed_sh, sh::sh_coeffs_for_degree};
use burn::tensor::{Transaction, s};
use glam::Vec3;
use std::fmt::Write as _;
use thiserror::Error;
use tokio::io::{AsyncWrite, AsyncWriteExt};

#[derive(Debug, Error)]
pub enum ExportError {
    #[error("Failed to fetch splat data from GPU")]
    FetchFailed,
    #[error("Failed to convert tensor data to f32 - data may be corrupted")]
    DataConversion,
    #[error("PLY serialization failed: {0}")]
    Serialize(#[from] serde_ply::SerializeError),
    #[error("Writing PLY data: {0}")]
    Write(#[from] std::io::Error),
}

const CORE_FIELDS: [&str; 14] = [
    "x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
    "f_dc_0", "f_dc_1", "f_dc_2",
];

/// Write the native checkpoint without holding the full SH readback, per-point
/// host objects and serialized output in memory together.
pub async fn write_splat_ply(
    writer: &mut (impl AsyncWrite + Unpin),
    splats: Splats,
    up_axis: Option<Vec3>,
    units_per_meter: f32,
) -> Result<(), ExportError> {
    write_chunks(writer, splats, up_axis, units_per_meter, 16_384).await
}

async fn write_chunks(
    writer: &mut (impl AsyncWrite + Unpin),
    splats: Splats,
    up_axis: Option<Vec3>,
    units_per_meter: f32,
    chunk_rows: usize,
) -> Result<(), ExportError> {
    let n = splats.num_splats() as usize;
    let degree = splats.sh_degree();
    let coeffs = sh_coeffs_for_degree(degree) as usize;
    let mode = if splats.render_mip { "mip" } else { "default" };
    let mut header =
        String::from("ply\nformat binary_little_endian 1.0\ncomment Exported from Brush\n");
    if let Some(up) = up_axis {
        writeln!(header, "comment Vertical axis: {} {} {}", up.x, up.y, up.z).unwrap();
    } else {
        header.push_str("comment Vertical axis: y\n");
    }
    writeln!(
        header,
        "comment SH degree: {degree}\ncomment SplatRenderMode: {mode}\nelement vertex {n}"
    )
    .unwrap();
    for field in CORE_FIELDS {
        writeln!(header, "property float {field}").unwrap();
    }
    for i in 0..3 * (coeffs - 1) {
        writeln!(header, "property float f_rest_{i}").unwrap();
    }
    header.push_str("end_header\n");
    writer.write_all(header.as_bytes()).await?;

    let mut bytes = Vec::with_capacity(chunk_rows.min(n) * (11 + 3 * coeffs) * 4);
    for start in (0..n).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(n);
        let mut part = splats.clone();
        part.transforms = part.transforms.map(|x| x.slice(s![start..end, ..]));
        part.sh_coeffs = part.sh_coeffs.map(|x| x.slice(s![start..end, .., ..]));
        part.raw_opacities = part.raw_opacities.map(|x| x.slice(s![start..end]));
        part.min_scale = part.min_scale.map(|x| x.slice(s![start..end]));
        if units_per_meter != 1.0 {
            part = part.scaled(units_per_meter);
        }
        part = part.bake_min_scale();
        let sh = packed_sh::decode(part.sh_coeffs.val().without_autodiff(), coeffs, 16);
        let data = Transaction::default()
            .register(part.transforms.val().without_autodiff())
            .register(part.raw_opacities.val().without_autodiff())
            .register(sh)
            .execute_async()
            .await
            .map_err(|_fetch| ExportError::FetchFailed)?;
        let mut data = data.into_iter();
        let mut next = || -> Result<Vec<f32>, ExportError> {
            data.next()
                .ok_or(ExportError::DataConversion)?
                .try_into_vec()
                .map_err(|_conversion| ExportError::DataConversion)
        };
        let transforms = next()?;
        let opacities = next()?;
        let colors = next()?;
        let rows = end - start;
        if transforms.len() != rows * 10
            || opacities.len() != rows
            || colors.len() != rows * coeffs * 3
        {
            return Err(ExportError::DataConversion);
        }
        bytes.clear();
        for ((t, opacity), sh) in transforms
            .chunks_exact(10)
            .zip(opacities)
            .zip(colors.chunks_exact(coeffs * 3))
        {
            let norm = (t[3] * t[3] + t[4] * t[4] + t[5] * t[5] + t[6] * t[6])
                .sqrt()
                .max(1e-12);
            for x in [
                t[0],
                t[1],
                t[2],
                t[7],
                t[8],
                t[9],
                opacity,
                t[3] / norm,
                t[4] / norm,
                t[5] / norm,
                t[6] / norm,
                sh[0],
                sh[1],
                sh[2],
            ] {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            for channel in 0..3 {
                for basis in sh[3..].chunks_exact(3) {
                    bytes.extend_from_slice(&basis[channel].to_le_bytes());
                }
            }
        }
        writer.write_all(&bytes).await?;
    }
    writer.flush().await?;
    Ok(())
}

pub async fn splat_to_ply(splats: Splats, up_axis: Option<Vec3>) -> Result<Vec<u8>, ExportError> {
    let mut bytes = Vec::new();
    write_splat_ply(&mut bytes, splats, up_axis, 1.0).await?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::load_splat_from_ply;
    use crate::test_utils::create_test_splats;

    use brush_render::gaussian_splats::SplatRenderMode;
    use std::io::Cursor;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[cfg(target_family = "wasm")]
    wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

    async fn assert_coeffs_match(orig: &Splats, imported: &Splats) {
        let orig_sh: Vec<f32> = orig
            .sh_coeffs
            .val()
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec()
            .expect("Failed to convert SH coefficients to vector");
        let import_sh: Vec<f32> = imported
            .sh_coeffs
            .val()
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec()
            .expect("Failed to convert SH coefficients to vector");

        assert_eq!(orig_sh.len(), import_sh.len());
        for (i, (&orig, &imported)) in orig_sh.iter().zip(import_sh.iter()).enumerate() {
            assert!(
                (orig - imported).abs() < 1e-6_f32,
                "SH coeffs mismatch at index {i}: orig={orig}, imported={imported}",
            );
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_sh_degree_exports() {
        let _device = brush_cube::test_helpers::test_device().await;
        for degree in 0..=2 {
            let splats = create_test_splats(degree);
            assert_eq!(splats.sh_degree(), degree);

            let bytes = splat_to_ply(splats, None).await.unwrap();
            let vertices = bytes
                .windows(11)
                .position(|s| s == b"end_header\n")
                .unwrap()
                + 11;
            assert_eq!(
                bytes.len() - vertices,
                4 * (11 + 3 * sh_coeffs_for_degree(degree) as usize)
            );
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_ply_field_count_matches_sh_degree() {
        let _device = brush_cube::test_helpers::test_device().await;
        let test_cases = [(0, 0), (1, 9), (2, 24)];

        for (degree, expected_rest_fields) in test_cases {
            let splats = create_test_splats(degree);
            let ply_bytes = splat_to_ply(splats, None).await.unwrap();
            let ply_string = String::from_utf8_lossy(&ply_bytes);

            let actual_rest_fields = ply_string.matches("property float f_rest_").count();
            assert_eq!(
                actual_rest_fields, expected_rest_fields,
                "Degree {degree} should have {expected_rest_fields} f_rest_ fields",
            );

            assert!(ply_string.contains("f_dc_0"));
            if expected_rest_fields > 0 {
                assert!(ply_string.contains("f_rest_0"));
                assert!(!ply_string.contains(&format!("f_rest_{expected_rest_fields}")));
            } else {
                assert!(!ply_string.contains("f_rest_0"));
            }
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_roundtrip_sh_coefficient_ordering() {
        let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();

        for degree in [0, 1, 2] {
            let original_splats = create_test_splats(degree);
            let ply_bytes = splat_to_ply(original_splats.clone(), None)
                .await
                .expect("Failed to serialize splats");

            let cursor = Cursor::new(ply_bytes);
            let imported_message = load_splat_from_ply(cursor, None)
                .await
                .expect("Failed to deserialize splats");
            let imported_splats = imported_message
                .data
                .into_splats(&device, SplatRenderMode::Default);

            assert_eq!(imported_splats.sh_degree(), degree);
            assert_coeffs_match(&original_splats, &imported_splats).await;
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn test_export_roundtrip_multiple_splats() {
        use crate::test_utils::create_test_splats_with_count;

        let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();
        let num_splats = 100;

        for degree in [0, 1, 2, 3] {
            let original = create_test_splats_with_count(degree, num_splats);
            assert_eq!(original.num_splats(), num_splats as u32);

            let ply_bytes = splat_to_ply(original.clone(), None)
                .await
                .expect("Failed to export splats");

            assert!(!ply_bytes.is_empty(), "Exported PLY should not be empty");

            let cursor = Cursor::new(ply_bytes);
            let imported_message = load_splat_from_ply(cursor, None)
                .await
                .expect("Failed to reimport exported splats");
            let imported = imported_message
                .data
                .into_splats(&device, SplatRenderMode::Default);

            assert_eq!(
                imported.num_splats(),
                num_splats as u32,
                "Splat count mismatch after roundtrip"
            );
            assert_eq!(imported.sh_degree(), degree);
            assert_coeffs_match(&original, &imported).await;
        }
    }

    #[wasm_bindgen_test(unsupported = tokio::test)]
    async fn streamed_export_handles_chunk_boundaries_and_packed_coefficients() {
        use crate::test_utils::create_test_splats_with_count;
        let device: burn::tensor::Device = brush_cube::test_helpers::test_device().await.into();
        let packed = create_test_splats_with_count(3, 17).with_packed_sh();
        let dense = packed.clone().with_unpacked_sh();
        let axis = Some(Vec3::Z);
        let mut bytes = Vec::new();
        write_chunks(&mut bytes, packed, axis, 10.0, 3)
            .await
            .unwrap();
        let expected = splat_to_ply(dense.scaled(10.0), axis).await.unwrap();
        assert_eq!(bytes, expected);
        let msg = load_splat_from_ply(Cursor::new(bytes), None).await.unwrap();
        assert_eq!(
            msg.data
                .into_splats(&device, SplatRenderMode::Default)
                .num_splats(),
            17
        );
    }
}
