//! Exact Modular predictors and the self-correcting (weighted) predictor state.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum PredictorId {
    Zero = 0,
    West = 1,
    North = 2,
    Gradient = 5,
    SelfCorrecting = 6,
}

pub(super) const DIV_LOOKUP: [u32; 65] = {
    let mut out = [0u32; 65];
    let mut i = 1usize;
    while i <= 64 {
        out[i] = (1u32 << 24) / (i as u32);
        i += 1;
    }
    out
};

#[derive(Clone, Copy)]
pub(super) struct ScPrediction {
    pub(super) prediction: i64,
    pub(super) max_error: i32,
    pub(super) subpred: [i64; 4],
}

/// Bit-for-bit replica of `jxl-modular`'s default `SelfCorrectingPredictor` (`default_wp = true`).
pub(super) struct SelfCorrectingState {
    pub(super) width: u32,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) true_err_row: Vec<i32>,
    pub(super) subpred_err_row: Vec<[u32; 4]>,
    pub(super) true_err_w: i32,
    pub(super) true_err_nw: i32,
    pub(super) true_err_n: i32,
    pub(super) true_err_ne: i32,
    pub(super) subpred_err_nw_ww: [u32; 4],
    pub(super) subpred_err_n_w: [u32; 4],
    pub(super) subpred_err_ne: [u32; 4],
}

impl SelfCorrectingState {
    pub(super) fn new(width: u32) -> Self {
        Self {
            width,
            x: 0,
            y: 0,
            true_err_row: vec![0i32; width as usize],
            subpred_err_row: vec![[0u32; 4]; width as usize],
            true_err_w: 0,
            true_err_nw: 0,
            true_err_n: 0,
            true_err_ne: 0,
            subpred_err_nw_ww: [0; 4],
            subpred_err_n_w: [0; 4],
            subpred_err_ne: [0; 4],
        }
    }

    #[inline(always)]
    pub(super) fn predict(&self, n: i32, nw: i32, ne: i32, w: i32, _nn: i32) -> ScPrediction {
        // Default WpHeader parameters: p1=16, p2=10, p3a=7, p3b=7, p3c=7, p3d=0, p3e=0,
        // w0=13, w1=12, w2=12, w3=12.
        let true_err_w = i64::from(self.true_err_w);
        let true_err_nw = i64::from(self.true_err_nw);
        let true_err_n = i64::from(self.true_err_n);
        let true_err_ne = i64::from(self.true_err_ne);

        let n3 = i64::from(n) << 3;
        let nw3 = i64::from(nw) << 3;
        let ne3 = i64::from(ne) << 3;
        let w3 = i64::from(w) << 3;

        let subpred = [
            w3 + ne3 - n3,
            n3 - (((true_err_w + true_err_n + true_err_ne) * 16) >> 5),
            w3 - (((true_err_w + true_err_n + true_err_nw) * 10) >> 5),
            n3 - (((true_err_nw + true_err_n + true_err_ne) * 7) >> 5),
        ];

        let mut subpred_err_sum = [0u32; 4];
        for i in 0..4 {
            subpred_err_sum[i] = self.subpred_err_nw_ww[i]
                .wrapping_add(self.subpred_err_n_w[i])
                .wrapping_add(self.subpred_err_ne[i]);
        }

        const WP_WN: [u32; 4] = [13, 12, 12, 12];
        let mut weight = [0u32; 4];
        for i in 0..4 {
            let err_sum = subpred_err_sum[i];
            let shift = ((u64::from(err_sum) + 1) >> 5).checked_ilog2().unwrap_or(0);
            weight[i] = 4 + ((WP_WN[i] * DIV_LOOKUP[((err_sum >> shift) as usize) + 1]) >> shift);
        }

        let sum_weights: u32 = weight[0] + weight[1] + weight[2] + weight[3];
        let log_weight = (u64::from(sum_weights) >> 4).ilog2();
        for w_i in &mut weight {
            *w_i >>= log_weight;
        }
        let sum_weights: u32 = weight[0] + weight[1] + weight[2] + weight[3];
        let mut s = (i64::from(sum_weights) >> 1) - 1;
        for i in 0..4 {
            s += subpred[i] * i64::from(weight[i]);
        }
        let mut prediction = (s * i64::from(DIV_LOOKUP[sum_weights as usize])) >> 24;
        if ((true_err_n ^ true_err_w) | (true_err_n ^ true_err_nw)) <= 0 {
            let min = n3.min(w3).min(ne3);
            let max = n3.max(w3).max(ne3);
            prediction = prediction.clamp(min, max);
        }

        let mut max_error = true_err_w;
        for err in [true_err_n, true_err_nw, true_err_ne] {
            if err.abs() > max_error.abs() {
                max_error = err;
            }
        }
        let _ = nw3;
        ScPrediction {
            prediction,
            max_error: max_error as i32,
            subpred,
        }
    }

    #[inline(always)]
    pub(super) fn record(&mut self, pred: ScPrediction, sample: i32) {
        let sample64 = i64::from(sample) << 3;
        let true_err = pred.prediction - sample64;
        let mut subpred_err = [0u32; 4];
        for i in 0..4 {
            subpred_err[i] = ((pred.subpred[i].abs_diff(sample64) + 3) >> 3) as u32;
        }

        let xu = self.x as usize;
        self.true_err_row[xu] = true_err as i32;
        self.subpred_err_row[xu] = subpred_err;
        self.x += 1;

        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row[0];
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row[0];
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if self.width <= 1 {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row[1];
                self.subpred_err_ne = self.subpred_err_row[1];
            }
        } else {
            self.true_err_w = true_err as i32;
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for i in 0..4 {
                self.subpred_err_n_w[i] = self.subpred_err_n_w[i].wrapping_add(subpred_err[i]);
            }
            if self.x + 1 >= self.width {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if self.y != 0 {
                let nx = self.x as usize;
                self.true_err_ne = self.true_err_row[nx + 1];
                self.subpred_err_ne = self.subpred_err_row[nx + 1];
            }
        }
    }
}

/// Bit-for-bit replica of `jxl-modular`'s `PredictorState` + `Properties`.
pub(super) struct ChannelPredictorState {
    pub(super) width: u32,
    pub(super) prev_row: Vec<i32>,
    pub(super) curr_row: Vec<i32>,
    pub(super) sc: Option<SelfCorrectingState>,
    pub(super) y: u32,
    pub(super) x: u32,
    pub(super) w: i32,
    pub(super) n: i32,
    pub(super) nw: i32,
    pub(super) prev_grad: i32,
}

impl ChannelPredictorState {
    pub(super) fn new(width: u32, use_sc: bool) -> Self {
        Self {
            width,
            prev_row: Vec::with_capacity(width as usize),
            curr_row: Vec::with_capacity(width as usize),
            sc: use_sc.then(|| SelfCorrectingState::new(width)),
            y: 0,
            x: 0,
            w: 0,
            n: 0,
            nw: 0,
            prev_grad: 0,
        }
    }

    #[inline(always)]
    pub(super) fn nn(&self) -> i32 {
        self.curr_row
            .get(self.x as usize)
            .copied()
            .unwrap_or(self.n)
    }

    #[inline(always)]
    pub(super) fn ne(&self) -> i32 {
        if self.prev_row.is_empty() || self.x + 1 >= self.width {
            self.n
        } else {
            self.prev_row[(self.x as usize) + 1]
        }
    }

    #[inline(always)]
    pub(super) fn ww(&self) -> i32 {
        if let Some(px) = self.x.checked_sub(2) {
            self.curr_row[px as usize]
        } else {
            self.w
        }
    }

    #[inline(always)]
    pub(super) fn step_properties(&self, channel_idx: u32) -> ([i32; 16], Option<ScPrediction>) {
        let ne = self.ne();
        let nn = self.nn();
        let ww = self.ww();
        let sc_pred = self
            .sc
            .as_ref()
            .map(|sc| sc.predict(self.n, self.nw, ne, self.w, nn));
        let w_nw = self.w.wrapping_sub(self.nw);
        let props = [
            channel_idx as i32,
            0, // stream_idx (only static-pruned if split on prop 1, which we never use)
            self.y as i32,
            self.x as i32,
            self.n.unsigned_abs() as i32,
            self.w.unsigned_abs() as i32,
            self.n,
            self.w,
            self.w.wrapping_sub(self.prev_grad),
            w_nw.wrapping_add(self.n),
            w_nw,
            self.nw.wrapping_sub(self.n),
            self.n.wrapping_sub(ne),
            self.n.wrapping_sub(nn),
            self.w.wrapping_sub(ww),
            sc_pred.map(|p| p.max_error).unwrap_or(0),
        ];
        (props, sc_pred)
    }

    #[inline(always)]
    pub(super) fn predict(&self, pred: PredictorId, sc_pred: Option<ScPrediction>) -> i32 {
        match pred {
            PredictorId::Zero => 0,
            PredictorId::West => self.w,
            PredictorId::North => self.n,
            PredictorId::Gradient => {
                let n = i64::from(self.n);
                let w = i64::from(self.w);
                let nw = i64::from(self.nw);
                (n + w - nw).clamp(w.min(n), w.max(n)) as i32
            }
            PredictorId::SelfCorrecting => {
                let p = sc_pred.map(|s| s.prediction).unwrap_or(0);
                ((p + 3) >> 3) as i32
            }
        }
    }

    #[inline(always)]
    pub(super) fn record(&mut self, prop9: i32, sc_pred: Option<ScPrediction>, sample: i32) {
        if let (Some(sc), Some(sp)) = (&mut self.sc, sc_pred) {
            sc.record(sp, sample);
        }
        let xu = self.x as usize;
        if xu < self.curr_row.len() {
            self.curr_row[xu] = sample;
        } else {
            self.curr_row.push(sample);
        }
        self.x += 1;

        if self.x >= self.width {
            self.y += 1;
            self.x = 0;
            std::mem::swap(&mut self.prev_row, &mut self.curr_row);
            self.prev_grad = 0;
            let n = self.prev_row[0];
            self.n = n;
            self.w = n;
            self.nw = n;
        } else {
            self.prev_grad = prop9;
            self.w = sample;
            if self.prev_row.is_empty() {
                self.nw = sample;
                self.n = sample;
            } else {
                self.nw = self.n;
                self.n = self.prev_row[self.x as usize];
            }
        }
    }
}
