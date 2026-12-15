use crate::adam_scaled::{AdamScaled, AdamState, MomentumState};
use brush_render::packed_sh::{coeffs_in_value_row, decode, encode, storage_width};
use burn::tensor::{Int, Tensor, s};

/// Compact rows from the primary image VJP. Row zero contains zeros, so
/// invisible splats still receive their ordinary zero-gradient Adam updates.
pub(crate) struct CompactShGrad {
    pub rows: Tensor<3>,
    pub compact_from_global: Tensor<1, Int>,
}

impl CompactShGrad {
    pub fn step(
        self,
        adam: &AdamScaled,
        lr: f64,
        values: Tensor<3>,
        extra_grad: Option<&Tensor<3>>,
        state: &mut AdamState<3>,
        quantize_momentum: bool,
    ) -> Tensor<3> {
        if extra_grad.is_none() {
            return adam.step_compact_sh(lr, values, self, state, quantize_momentum);
        }
        // A separate regularizer can contribute an arbitrary dense SH gradient.
        // Bound its temporary gather by bytes even at SH4.
        let [_, width, channels] = values.dims();
        let bytes_per_row = coeffs_in_value_row(width, channels) * 3 * size_of::<f32>();
        let rows_per_block = ((4 << 20) / bytes_per_row).max(1);
        self.step_blocks(
            adam,
            lr,
            &values,
            extra_grad,
            state,
            rows_per_block,
            quantize_momentum,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_blocks(
        self,
        adam: &AdamScaled,
        lr: f64,
        values: &Tensor<3>,
        extra_grad: Option<&Tensor<3>>,
        state: &mut AdamState<3>,
        rows_per_block: usize,
        quantize_momentum: bool,
    ) -> Tensor<3> {
        let [n, width, channels] = values.dims();
        let coeffs = coeffs_in_value_row(width, channels);
        let packed_values = channels == 1;
        let packed_momentum = quantize_momentum && coeffs > 1;
        assert_eq!(
            self.compact_from_global.dims(),
            [n],
            "one gradient index per model row"
        );
        let previous = state.momentum.take();
        let m1_shape = if packed_momentum {
            [n, storage_width(coeffs, 8), 1]
        } else {
            [n, coeffs, 3]
        };
        // A one-block step returns its own buffers directly.
        let multiple_blocks = n > rows_per_block || n == 0;
        let mut output = multiple_blocks.then(|| values.empty_like());
        let mut m1 = multiple_blocks.then(|| Tensor::empty(m1_shape, &values.device()));
        let mut m2 = multiple_blocks.then(|| Tensor::empty([n, 1, 1], &values.device()));
        let time = previous.as_ref().map_or(1, |m| m.time + 1);
        for start in (0..n).step_by(rows_per_block) {
            let end = (start + rows_per_block).min(n);
            let ids = self.compact_from_global.clone().slice(s![start..end]);
            let mut grad = brush_render::bwd::compact_adam::expand_rows(
                self.rows.clone().select(0, ids),
                coeffs,
            );
            // A future regularizer can add a gradient directly to the model's
            // SH parameter. Combine it before computing the row mean-square.
            if let Some(extra) = extra_grad {
                grad = grad + extra.clone().slice(s![start..end, .., ..]);
            }
            let mut block = AdamState {
                scaling: state.scaling.clone(),
                reduce_moment_2: true,
                momentum: previous.as_ref().map(|m| MomentumState {
                    moment_1: decode(m.moment_1.clone().slice(s![start..end, .., ..]), coeffs, 8),
                    moment_2: m.moment_2.clone().slice(s![start..end, .., ..]),
                    time: m.time,
                }),
            };
            let src = decode(values.clone().slice(s![start..end, .., ..]), coeffs, 16);
            let next = adam.step(lr, src, &grad, None, &mut block);
            let next = if packed_values {
                encode(next, 16)
            } else {
                next
            };
            let mut moments = block.momentum.expect("Adam initializes both moments");
            if packed_momentum {
                moments.moment_1 = encode(moments.moment_1, 8);
            }
            if start == 0 && end == n {
                state.momentum = Some(moments);
                return next;
            }
            output = Some(
                output
                    .take()
                    .unwrap()
                    .slice_assign(s![start..end, .., ..], next),
            );
            m1 = Some(
                m1.take()
                    .unwrap()
                    .slice_assign(s![start..end, .., ..], moments.moment_1),
            );
            m2 = Some(
                m2.take()
                    .unwrap()
                    .slice_assign(s![start..end, .., ..], moments.moment_2),
            );
        }
        state.momentum = Some(MomentumState {
            moment_1: m1.unwrap(),
            moment_2: m2.unwrap(),
            time,
        });
        output.unwrap()
    }
}
