//! Compact, time-major projection of an already admitted rig.
use super::CameraRows;

/// Immutable sparse output schedule. The full bank has no plan. The common
/// fixed-subset case stores one row irrespective of the number of exposures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputPlan {
    cameras: usize,
    steps: usize,
    rows: CameraRows,
    varying_indices: Vec<usize>,
}

impl OutputPlan {
    pub fn compile(
        rows: Option<&[Vec<usize>]>,
        cameras: usize,
        steps: usize,
    ) -> Result<Option<Self>, String> {
        let Some(rows) = rows else { return Ok(None) };
        if steps == 0 || cameras == 0 || rows.len() != steps || cameras.checked_mul(steps).is_none()
        {
            return Err(format!(
                "output_cameras_by_timestep requires {steps} rows and a valid nonempty rig"
            ));
        }
        let same = rows[1..].iter().all(|r| r == &rows[0]);
        let mut rows = if same {
            rows[..1].to_vec()
        } else {
            rows.to_vec()
        };
        for (t, row) in rows.iter_mut().enumerate() {
            if row.is_empty() || row.len() > cameras || row.iter().any(|&id| id >= cameras) {
                return Err(format!(
                    "output camera row {t} must contain unique camera IDs in 0..{cameras}"
                ));
            }
            row.sort_unstable();
            if row.windows(2).any(|w| w[0] == w[1]) {
                return Err(format!("duplicate output camera at timestep {t}"));
            }
        }
        if rows.iter().all(|r| r.len() == cameras) {
            return Ok(None);
        }
        if rows[1..].iter().all(|r| r == &rows[0]) {
            rows.truncate(1);
        }
        let mut varying_indices = Vec::new();
        if rows.len() > 1 {
            for (t, row) in rows.iter().enumerate() {
                varying_indices.extend(row.iter().map(|&id| t * cameras + id));
            }
        }
        Ok(Some(Self {
            cameras,
            steps,
            rows,
            varying_indices,
        }))
    }

    pub fn matches_rig(&self, cameras: usize, steps: usize) -> bool {
        (self.cameras, self.steps) == (cameras, steps)
    }

    pub fn row(&self, timestep: usize) -> &[usize] {
        if timestep >= self.steps {
            return &[];
        }
        &self.rows[if self.rows.len() == 1 { 0 } else { timestep }]
    }

    pub fn rows(&self) -> CameraRows {
        (0..self.steps).map(|t| self.row(t).to_vec()).collect()
    }

    pub fn view_count(&self) -> usize {
        if self.rows.len() == 1 {
            self.steps * self.rows[0].len()
        } else {
            self.varying_indices.len()
        }
    }

    /// Map a valid compact plane ordinal into the original dense metadata array.
    pub fn dense_index(&self, ordinal: usize) -> usize {
        if self.rows.len() == 1 {
            let row = &self.rows[0];
            ordinal / row.len() * self.cameras + row[ordinal % row.len()]
        } else {
            self.varying_indices[ordinal]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_sparse_and_dense_schedules() {
        let plan = |r: CameraRows| OutputPlan::compile(Some(&r), 3, 2);
        for r in [
            vec![],
            vec![vec![0]],
            vec![vec![], vec![2]],
            vec![vec![0], vec![3]],
            vec![vec![0, 0], vec![1]],
        ] {
            assert!(plan(r).is_err());
        }
        assert!(plan(vec![vec![2, 1, 0]; 2]).unwrap().is_none());
        for (rows, expected) in [
            (vec![vec![1]; 2], vec![1, 4]),
            (vec![vec![2, 0], vec![0, 2]], vec![0, 2, 3, 5]),
            (vec![vec![2, 0], vec![2, 1]], vec![0, 2, 4, 5]),
            (vec![vec![0], vec![2, 1]], vec![0, 4, 5]),
        ] {
            let p = plan(rows).unwrap().unwrap();
            assert_eq!(
                (0..p.view_count())
                    .map(|i| p.dense_index(i))
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(p.row(2).is_empty());
            assert_eq!(p.rows.len() == 1, p.row(0) == p.row(1));
        }
    }
}
