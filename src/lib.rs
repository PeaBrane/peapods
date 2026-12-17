mod execution;
mod potts;
mod xy;
use execution::{
    coupling_count, execute, physics_dict, pt_dict, pt_snapshot, set_array, warmup_sweeps,
};
use spin_sim::simulation::realization::realization_seed;
use spin_sim::simulation::run_sweep_parallel_with_physics;
use spin_sim::statistics::physics::PhysicsOptions;

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use spin_sim::config::*;
use spin_sim::geometry::Boundary;
use spin_sim::statistics::DisorderSample;
use spin_sim::{ClusterStats, GraphObservationSummary, Lattice, Realization};

#[pyclass]
struct IsingSimulation {
    lattice: Lattice,
    n_replicas: usize,
    n_temps: usize,
    n_realizations: usize,
    constructor_seed: u64,
    realizations: Vec<Realization>,
}

fn set_graph_observation<'py>(
    py: Python<'py>,
    output: &Bound<'py, PyDict>,
    name: &str,
    summaries: &[&GraphObservationSummary],
) -> PyResult<()> {
    if summaries.is_empty() {
        return Ok(());
    }

    let n_disorder = summaries.len();
    let n_temps = summaries[0].observation_count.len();
    let n_sizes = summaries[0].cluster_size_counts.first().map_or(0, Vec::len);
    let graph = PyDict::new(py);
    graph.set_item(
        "observation_count",
        Array2::from_shape_fn((n_disorder, n_temps), |(d, t)| {
            summaries[d].observation_count[t]
        })
        .into_pyarray(py),
    )?;
    graph.set_item(
        "cluster_size_counts",
        Array3::from_shape_fn((n_disorder, n_temps, n_sizes), |(d, t, size)| {
            summaries[d].cluster_size_counts[t][size]
        })
        .into_pyarray(py),
    )?;
    graph.set_item(
        "top_four_component_fractions",
        Array3::from_shape_fn((n_disorder, n_temps, 4), |(d, t, k)| {
            summaries[d].top_four_component_fractions[t][k]
        })
        .into_pyarray(py),
    )?;
    graph.set_item(
        "active_bond_density",
        Array2::from_shape_fn((n_disorder, n_temps), |(d, t)| {
            summaries[d].active_bond_density[t]
        })
        .into_pyarray(py),
    )?;
    graph.set_item(
        "large_component_count",
        Array2::from_shape_fn((n_disorder, n_temps), |(d, t)| {
            summaries[d].large_component_count[t]
        })
        .into_pyarray(py),
    )?;

    let per_temperature = |field: fn(&GraphObservationSummary) -> &Vec<f64>| {
        Array2::from_shape_fn((n_disorder, n_temps), |(d, t)| field(summaries[d])[t])
    };
    for (name, field) in [
        (
            "cluster_s2",
            (|s| &s.cluster_s2) as fn(&GraphObservationSummary) -> &Vec<f64>,
        ),
        ("cluster_s4", |s| &s.cluster_s4),
        ("cluster_s2_squared", |s| &s.cluster_s2_squared),
    ] {
        graph.set_item(name, per_temperature(field).into_pyarray(py))?;
    }
    if let Some(axes) = summaries[0].wrapping_axes.as_ref() {
        let n_axes = axes.first().map_or(0, Vec::len);
        graph.set_item(
            "wrapping_axes",
            Array3::from_shape_fn((n_disorder, n_temps, n_axes), |(d, t, axis)| {
                summaries[d].wrapping_axes.as_ref().unwrap()[t][axis]
            })
            .into_pyarray(py),
        )?;
        type Optional = fn(&GraphObservationSummary) -> &Option<Vec<f64>>;
        let optional: [(&str, Optional); 4] = [
            ("wrapping_any", |s| &s.wrapping_any),
            ("wrapping_all", |s| &s.wrapping_all),
            ("wrapping_cluster_count", |s| &s.wrapping_cluster_count),
            ("wrapping_fraction", |s| &s.wrapping_fraction),
        ];
        for (name, field) in optional {
            graph.set_item(
                name,
                Array2::from_shape_fn((n_disorder, n_temps), |(d, t)| {
                    field(summaries[d]).as_ref().unwrap()[t]
                })
                .into_pyarray(py),
            )?;
        }
    }

    if summaries[0].winding.is_some() {
        for (name, index) in [
            ("winding_x", 0),
            ("winding_y", 1),
            ("winding_either", 2),
            ("winding_both", 3),
        ] {
            graph.set_item(
                name,
                Array2::from_shape_fn((n_disorder, n_temps), |(d, t)| {
                    summaries[d].winding.as_ref().unwrap()[t][index]
                })
                .into_pyarray(py),
            )?;
        }
    }

    output.set_item(name, graph)
}

#[pymethods]
impl IsingSimulation {
    #[new]
    #[pyo3(signature = (lattice_shape, couplings, temperatures, n_replicas=None, neighbor_offsets=None, seed=None))]
    fn new(
        lattice_shape: Vec<usize>,
        couplings: PyReadonlyArrayDyn<f32>,
        temperatures: PyReadonlyArray1<f32>,
        n_replicas: Option<usize>,
        neighbor_offsets: Option<Vec<Vec<i64>>>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if lattice_shape.is_empty() || lattice_shape.contains(&0) || n_replicas == Some(0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "lattice extents and replica count must be positive",
            ));
        }
        if let Some(offsets) = &neighbor_offsets {
            if offsets.is_empty() || offsets.iter().any(|v| v.len() != lattice_shape.len()) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "invalid neighbor offsets",
                ));
            }
        }
        let lattice = if let Some(offsets) = neighbor_offsets {
            let offsets: Vec<Vec<isize>> = offsets
                .into_iter()
                .map(|v| v.into_iter().map(|x| x as isize).collect())
                .collect();
            Lattice::with_offsets(lattice_shape, offsets)
        } else {
            Lattice::new(lattice_shape)
        };
        if lattice.has_self_neighbors() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a neighbor offset maps sites to themselves; lattice extents of 1 are not supported",
            ));
        }
        let n_spins = lattice.n_spins;
        let n_neighbors = lattice.n_neighbors;
        let n_replicas = n_replicas.unwrap_or(1);

        let temps_raw = temperatures.as_slice()?;
        let n_temps = temps_raw.len();
        if n_temps == 0 || temps_raw.iter().any(|t| !t.is_finite() || *t <= 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "temperatures must be positive and finite",
            ));
        }

        let n_realizations = coupling_count(couplings.shape(), &lattice.shape, n_neighbors)?;

        let couplings_raw = couplings.as_slice()?;
        if couplings_raw.iter().any(|j| !j.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "couplings must be finite",
            ));
        }
        let chunk_size = n_spins * n_neighbors;

        let constructor_seed = seed.unwrap_or(42);

        let mut realizations = Vec::with_capacity(n_realizations);
        for r in 0..n_realizations {
            let coup_chunk = couplings_raw[r * chunk_size..(r + 1) * chunk_size].to_vec();
            let base_seed = realization_seed(constructor_seed, r);
            realizations.push(Realization::new(
                &lattice, coup_chunk, temps_raw, n_replicas, base_seed,
            ));
        }

        Ok(Self {
            lattice,
            n_replicas,
            n_temps,
            n_realizations,
            constructor_seed,
            realizations,
        })
    }

    #[pyo3(signature = (
        n_sweeps,
        sweep_mode,
        cluster_update_interval=None,
        cluster_mode=None,
        cluster_action=None,
        pt_interval=None,
        pt_schedule=None,
        overlap_cluster_update_interval=None,
        overlap_cluster_build_mode=None,
        overlap_cluster_mode=None,
        overlap_cluster_action=None,
        overlap_cluster_max_temperature=None,
        warmup_ratio=None,
        collect_cluster_stats=None,
        autocorrelation_max_lag=None,
        autocorrelation_backend=None,
        sequential=None,
        equilibration_diagnostic=None,
        snapshot_interval=None,
        collect_physics=false,
        displacements=None,
        block_size=None,
        conditional_link_overlap=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        n_sweeps: usize,
        sweep_mode: &str,
        cluster_update_interval: Option<usize>,
        cluster_mode: Option<&str>,
        cluster_action: Option<&str>,
        pt_interval: Option<usize>,
        pt_schedule: Option<&str>,
        overlap_cluster_update_interval: Option<usize>,
        overlap_cluster_build_mode: Option<&str>,
        overlap_cluster_mode: Option<&str>,
        overlap_cluster_action: Option<&str>,
        overlap_cluster_max_temperature: Option<f32>,
        warmup_ratio: Option<f64>,
        collect_cluster_stats: Option<bool>,
        autocorrelation_max_lag: Option<usize>,
        autocorrelation_backend: Option<&str>,
        sequential: Option<bool>,
        equilibration_diagnostic: Option<bool>,
        snapshot_interval: Option<usize>,
        collect_physics: bool,
        displacements: Option<Vec<Vec<isize>>>,
        block_size: Option<usize>,
        conditional_link_overlap: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let warmup = warmup_ratio.unwrap_or(0.25);
        let warmup_sweeps = warmup_sweeps(n_sweeps, warmup)?;
        let collect_cluster_stats = collect_cluster_stats.unwrap_or(false);

        let sweep_mode_enum =
            SweepMode::try_from(sweep_mode).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let pt_schedule = PtSchedule::try_from(pt_schedule.unwrap_or("full_ladder"))
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        let autocorrelation_backend =
            AutocorrelationBackend::try_from(autocorrelation_backend.unwrap_or("ring"))
                .map_err(pyo3::exceptions::PyValueError::new_err)?;

        let cluster_update = cluster_update_interval
            .map(|interval| {
                let mode_str = cluster_mode.unwrap_or("sw");
                let mode = ClusterMode::try_from(mode_str)
                    .map_err(pyo3::exceptions::PyValueError::new_err);
                let action = ClusterAction::try_from(cluster_action.unwrap_or("update"))
                    .map_err(pyo3::exceptions::PyValueError::new_err);
                mode.and_then(|m| {
                    action.map(|action| ClusterConfig {
                        interval,
                        mode: m,
                        action,
                        collect_stats: collect_cluster_stats || action == ClusterAction::Observe,
                    })
                })
            })
            .transpose()?;

        let overlap_cluster = overlap_cluster_update_interval
            .map(|interval| {
                let build_mode_str = overlap_cluster_build_mode.unwrap_or("houdayer");
                let oc_mode_str = overlap_cluster_mode.unwrap_or("wolff");

                let modes = spin_sim::config::parse_overlap_modes(build_mode_str)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                let oc_mode = ClusterMode::try_from(oc_mode_str).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "unknown overlap_cluster_mode '{oc_mode_str}', expected 'wolff' or 'sw'"
                    ))
                })?;
                let action = ClusterAction::try_from(overlap_cluster_action.unwrap_or("update"))
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;

                Ok::<_, PyErr>(OverlapClusterConfig {
                    interval,
                    modes,
                    cluster_mode: oc_mode,
                    action,
                    collect_stats: collect_cluster_stats || action == ClusterAction::Observe,
                    snapshot_interval,
                    max_temperature: overlap_cluster_max_temperature,
                })
            })
            .transpose()?;

        let config = SimConfig {
            n_sweeps,
            warmup_sweeps,
            sweep_mode: sweep_mode_enum,
            cluster_update,
            pt_interval,
            pt_schedule,
            overlap_cluster,
            autocorrelation_max_lag,
            autocorrelation_backend,
            sequential: sequential.unwrap_or(false),
            equilibration_diagnostic: equilibration_diagnostic.unwrap_or(false),
            conditional_link_overlap,
        };

        let n_replicas = self.n_replicas;
        let n_temps = self.n_temps;

        let physics_options = (collect_physics || displacements.is_some() || block_size.is_some())
            .then(|| PhysicsOptions {
                displacements: displacements.unwrap_or_default(),
                block_size,
                vortices: false,
            });
        // PT counters persist in the realizations; report this call's increments.
        let pt_before = pt_snapshot(&self.realizations);
        let agg = execute(
            py,
            n_sweeps,
            self.n_realizations,
            |interrupted, progress| {
                run_sweep_parallel_with_physics(
                    &self.lattice,
                    &mut self.realizations,
                    n_replicas,
                    n_temps,
                    &config,
                    interrupted,
                    progress,
                    physics_options.as_ref(),
                )
            },
        )?;

        let dict = PyDict::new(py);
        set_cluster_work(py, &dict, &agg.cluster_stats, n_temps)?;
        if !agg.per_disorder_physics.is_empty() {
            let temperatures: Vec<f64> = self.realizations[0].temperatures[..n_temps]
                .iter()
                .map(|&t| t as f64)
                .collect();
            dict.set_item(
                "physics",
                physics_dict(
                    py,
                    &self.lattice.shape,
                    &temperatures,
                    &agg.per_disorder_physics.iter().collect::<Vec<_>>(),
                    1,
                    None,
                )?,
            )?;
        }

        dict.set_item("mags", Array1::from(agg.mags).into_pyarray(py))?;
        dict.set_item("mags2", Array1::from(agg.mags2).into_pyarray(py))?;
        dict.set_item("mags4", Array1::from(agg.mags4).into_pyarray(py))?;
        dict.set_item("energies", Array1::from(agg.energies).into_pyarray(py))?;
        dict.set_item("energies2", Array1::from(agg.energies2).into_pyarray(py))?;
        dict.set_item(
            "energy_variance",
            Array1::from(agg.energy_variance).into_pyarray(py),
        )?;

        let ov = agg.overlap_stats;
        if !ov.overlap.is_empty() {
            dict.set_item("overlap", Array1::from(ov.overlap).into_pyarray(py))?;
            dict.set_item("overlap2", Array1::from(ov.overlap2).into_pyarray(py))?;
            dict.set_item("overlap4", Array1::from(ov.overlap4).into_pyarray(py))?;
            dict.set_item(
                "link_overlap",
                Array1::from(ov.link_overlap).into_pyarray(py),
            )?;
            dict.set_item(
                "link_overlap2",
                Array1::from(ov.link_overlap2).into_pyarray(py),
            )?;
            dict.set_item(
                "link_overlap4",
                Array1::from(ov.link_overlap4).into_pyarray(py),
            )?;

            if !ov.histogram.is_empty() {
                let hist_py: Vec<_> = ov
                    .histogram
                    .into_iter()
                    .map(|hist| Array1::from(hist).into_pyarray(py))
                    .collect();
                dict.set_item("overlap_histogram", hist_py)?;
            }

            if !ov.ql_at_q_sum.is_empty() {
                let n_ql_temps = ov.ql_at_q_sum.len();
                let n_ql_bins = ov.ql_at_q_sum[0].len();
                let arr =
                    Array2::from_shape_fn((n_ql_temps, n_ql_bins), |(t, b)| ov.ql_at_q_sum[t][b])
                        .into_pyarray(py);
                dict.set_item("ql_at_q_sum", arr)?;

                let arr2 =
                    Array2::from_shape_fn((n_ql_temps, n_ql_bins), |(t, b)| ov.ql2_at_q_sum[t][b])
                        .into_pyarray(py);
                dict.set_item("ql2_at_q_sum", arr2)?;
            }

            if !ov.per_sample_histogram.is_empty() {
                let n_real = ov.per_sample_histogram.len();
                let n_hist_temps = ov.per_sample_histogram[0].len();
                let n_bins = ov.per_sample_histogram[0].first().map_or(0, |v| v.len());
                let arr = Array3::from_shape_fn((n_real, n_hist_temps, n_bins), |(r, t, b)| {
                    ov.per_sample_histogram[r][t][b]
                })
                .into_pyarray(py);
                dict.set_item("per_sample_overlap_histogram", arr)?;
            }

            if !ov.per_sample_ql_at_q_sum.is_empty() {
                let n_real = ov.per_sample_ql_at_q_sum.len();
                let n_ps_temps = ov.per_sample_ql_at_q_sum[0].len();
                let n_ps_bins = ov.per_sample_ql_at_q_sum[0].first().map_or(0, |v| v.len());
                let arr = Array3::from_shape_fn((n_real, n_ps_temps, n_ps_bins), |(r, t, b)| {
                    ov.per_sample_ql_at_q_sum[r][t][b]
                })
                .into_pyarray(py);
                dict.set_item("per_sample_ql_at_q_sum", arr)?;

                let arr2 = Array3::from_shape_fn((n_real, n_ps_temps, n_ps_bins), |(r, t, b)| {
                    ov.per_sample_ql2_at_q_sum[r][t][b]
                })
                .into_pyarray(py);
                dict.set_item("per_sample_ql2_at_q_sum", arr2)?;
            }
        }

        let per_disorder = PyDict::new(py);
        let cluster_observations = PyDict::new(py);
        let observation_sets = [
            (
                "fk",
                agg.per_disorder_cluster_observations
                    .iter()
                    .filter_map(|observations| observations.fk.as_ref())
                    .collect::<Vec<_>>(),
            ),
            (
                "houdayer",
                agg.per_disorder_cluster_observations
                    .iter()
                    .filter_map(|observations| observations.houdayer.as_ref())
                    .collect::<Vec<_>>(),
            ),
            (
                "jorg",
                agg.per_disorder_cluster_observations
                    .iter()
                    .filter_map(|observations| observations.jorg.as_ref())
                    .collect::<Vec<_>>(),
            ),
            (
                "cmr_blue",
                agg.per_disorder_cluster_observations
                    .iter()
                    .filter_map(|observations| observations.cmr_blue.as_ref())
                    .collect::<Vec<_>>(),
            ),
        ];
        let mut has_observations = false;
        for (name, summaries) in observation_sets {
            if summaries.len() != self.n_realizations {
                continue;
            }
            set_graph_observation(py, &cluster_observations, name, &summaries)?;
            has_observations = true;
        }
        if has_observations {
            per_disorder.set_item("cluster_observations", cluster_observations)?;
        }

        if pt_interval.is_some() {
            // Round trips are counted per walker: index (replica, t) is the system that
            // started at that slot, not whichever system sits there now.
            let pt = pt_dict(
                py,
                &self.realizations,
                &pt_before,
                self.n_replicas,
                self.n_temps,
            )?;
            per_disorder.set_item("parallel_tempering", pt)?;
        }
        set_disorder_samples(py, &per_disorder, &agg.per_disorder, n_temps)?;
        dict.set_item("per_disorder", per_disorder)?;

        if agg
            .cluster_stats
            .fk_csd
            .iter()
            .any(|h| h.iter().any(|&c| c > 0))
        {
            let csd_py: Vec<_> = agg
                .cluster_stats
                .fk_csd
                .into_iter()
                .map(|hist| Array1::from(hist).into_pyarray(py))
                .collect();
            dict.set_item("fk_csd", csd_py)?;
        }

        let has_any_ov_csd = agg
            .cluster_stats
            .overlap_csd
            .iter()
            .any(|mode| mode.iter().any(|h| h.iter().any(|&c| c > 0)));
        if has_any_ov_csd {
            let csd_py: Vec<Vec<_>> = agg
                .cluster_stats
                .overlap_csd
                .into_iter()
                .map(|mode_csd| {
                    mode_csd
                        .into_iter()
                        .map(|hist| Array1::from(hist).into_pyarray(py))
                        .collect()
                })
                .collect();
            dict.set_item("overlap_csd", csd_py)?;
        }

        let has_any_top = agg
            .cluster_stats
            .top_cluster_sizes
            .iter()
            .any(|mode| !mode.is_empty());
        if has_any_top {
            let top_py: Vec<_> = agg
                .cluster_stats
                .top_cluster_sizes
                .iter()
                .map(|mode_tops| {
                    let n_t = mode_tops.len();
                    Array2::from_shape_fn((n_t, 4), |(t, k)| mode_tops[t][k]).into_pyarray(py)
                })
                .collect();
            dict.set_item("top_cluster_sizes", top_py)?;
        }

        if !agg.diagnostics.mags2_tau.is_empty() {
            dict.set_item(
                "mags2_tau",
                Array1::from(agg.diagnostics.mags2_tau).into_pyarray(py),
            )?;
        }

        if !agg.diagnostics.overlap2_tau.is_empty() {
            dict.set_item(
                "overlap2_tau",
                Array1::from(agg.diagnostics.overlap2_tau).into_pyarray(py),
            )?;
        }
        if let Some(lag) = agg.diagnostics.autocorrelation_lag {
            dict.set_item("autocorrelation_lag", lag)?;
            dict.set_item(
                "energy_tau",
                Array1::from(agg.diagnostics.energy_tau).into_pyarray(py),
            )?;
            for (name, flags) in [
                ("mags2_tau_converged", agg.diagnostics.mags2_tau_converged),
                (
                    "overlap2_tau_converged",
                    agg.diagnostics.overlap2_tau_converged,
                ),
                ("energy_tau_converged", agg.diagnostics.energy_tau_converged),
            ] {
                if !flags.is_empty() {
                    dict.set_item(name, Array1::from(flags).into_pyarray(py))?;
                }
            }
        }

        let ckpts = &agg.diagnostics.equil_checkpoints;
        if !ckpts.is_empty() {
            let n_ckpts = ckpts.len();
            let equil_sweeps: Vec<u64> = ckpts.iter().map(|c| c.sweep as u64).collect();
            dict.set_item("equil_sweeps", Array1::from(equil_sweeps).into_pyarray(py))?;

            let equil_energy_avg =
                Array2::from_shape_fn((n_ckpts, n_temps), |(i, t)| ckpts[i].energy_avg[t])
                    .into_pyarray(py);
            dict.set_item("equil_energy_avg", equil_energy_avg)?;

            let equil_link_overlap_avg =
                Array2::from_shape_fn((n_ckpts, n_temps), |(i, t)| ckpts[i].link_overlap_avg[t])
                    .into_pyarray(py);
            dict.set_item("equil_link_overlap_avg", equil_link_overlap_avg)?;

            let equil_overlap2_avg =
                Array2::from_shape_fn((n_ckpts, n_temps), |(i, t)| ckpts[i].overlap2_avg[t])
                    .into_pyarray(py);
            dict.set_item("equil_overlap2_avg", equil_overlap2_avg)?;
        }

        if !agg.cluster_snapshots.is_empty() {
            let n_spins = self.lattice.n_spins;
            let snaps: Vec<Bound<'py, PyDict>> = agg
                .cluster_snapshots
                .iter()
                .map(|s| {
                    let d = PyDict::new(py);
                    d.set_item("sweep_id", s.sweep_id)?;
                    d.set_item("mode_idx", s.mode_idx)?;

                    let n_st = s.cluster_ids.len();
                    let ids = Array2::from_shape_fn((n_st, n_spins), |(t, i)| {
                        s.cluster_ids[t].get(i).copied().unwrap_or(0)
                    })
                    .into_pyarray(py);
                    d.set_item("cluster_ids", ids)?;

                    if let Some(ref blue) = s.blue_ids {
                        let blue_arr = Array2::from_shape_fn((n_st, n_spins), |(t, i)| {
                            blue[t].get(i).copied().unwrap_or(0)
                        })
                        .into_pyarray(py);
                        d.set_item("blue_ids", blue_arr)?;
                    }

                    let sp = Array3::from_shape_fn((n_st, 2, n_spins), |(t, r, i)| {
                        s.spins[t][r].get(i).copied().unwrap_or(0)
                    })
                    .into_pyarray(py);
                    d.set_item("spins", sp)?;

                    let sid = Array2::from_shape_fn((n_st, 2), |(t, r)| s.system_ids[t][r] as u64)
                        .into_pyarray(py);
                    d.set_item("system_ids", sid)?;

                    Ok(d)
                })
                .collect::<PyResult<Vec<_>>>()?;
            dict.set_item("cluster_snapshots", snaps)?;
        }

        Ok(dict)
    }

    fn get_spins<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i8>>> {
        Ok(Array1::from(self.realizations[0].spins.clone()).into_pyarray(py))
    }

    #[pyo3(signature = (seed=None))]
    fn reset(&mut self, seed: Option<u64>) {
        let base_seed = seed.unwrap_or(self.constructor_seed);
        let n_replicas = self.n_replicas;
        let n_temps = self.n_temps;
        let lattice = &self.lattice;
        for (r, real) in self.realizations.iter_mut().enumerate() {
            real.reset(lattice, n_replicas, n_temps, realization_seed(base_seed, r));
        }
    }
}

/// Per-bond factors in {-1, 0, 1} that give periodic couplings the boundary
/// conditions `boundaries` (one of "periodic", "open", "antiperiodic" per
/// dimension), shaped like the couplings: `(*lattice_shape, n_neighbors)`.
#[pyfunction]
#[pyo3(signature = (lattice_shape, boundaries, neighbor_offsets=None))]
fn boundary_factors<'py>(
    py: Python<'py>,
    lattice_shape: Vec<usize>,
    boundaries: Vec<String>,
    neighbor_offsets: Option<Vec<Vec<isize>>>,
) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::exceptions::PyValueError;
    if lattice_shape.is_empty() || lattice_shape.contains(&0) {
        return Err(PyValueError::new_err("lattice extents must be positive"));
    }
    if neighbor_offsets.as_ref().is_some_and(|offsets| {
        offsets.is_empty() || offsets.iter().any(|o| o.len() != lattice_shape.len())
    }) {
        return Err(PyValueError::new_err("invalid neighbor offsets"));
    }
    let boundaries = boundaries
        .iter()
        .map(|b| Boundary::try_from(b.as_str()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyValueError::new_err)?;
    let lattice = match neighbor_offsets {
        Some(offsets) => Lattice::with_offsets(lattice_shape.clone(), offsets),
        None => Lattice::new(lattice_shape.clone()),
    };
    let factors = lattice
        .boundary_factors(&boundaries)
        .map_err(PyValueError::new_err)?;
    let shape: Vec<usize> = lattice_shape
        .into_iter()
        .chain(std::iter::once(lattice.n_neighbors))
        .collect();
    let array = numpy::ndarray::ArrayD::from_shape_vec(numpy::ndarray::IxDyn(&shape), factors)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    Ok(array.into_pyarray(py).into_any())
}

/// Per-disorder thermal averages under `per_disorder["moments"]`, `[n_disorder,
/// n_temps]` each; overlap and τ entries only where measured.
fn set_disorder_samples<'py>(
    py: Python<'py>,
    per_disorder: &Bound<'py, PyDict>,
    samples: &[DisorderSample],
    n_temps: usize,
) -> PyResult<()> {
    let moments = PyDict::new(py);
    type Field = fn(&DisorderSample) -> &Vec<f64>;
    let fields: [(&str, Field); 12] = [
        ("mags2", |s| &s.mags2),
        ("mags4", |s| &s.mags4),
        ("energies", |s| &s.energies),
        ("energy_variance", |s| &s.energy_variance),
        ("overlap2", |s| &s.overlap2),
        ("overlap4", |s| &s.overlap4),
        ("link_overlap", |s| &s.link_overlap),
        ("link_overlap2", |s| &s.link_overlap2),
        ("link_overlap4", |s| &s.link_overlap4),
        ("mags2_tau", |s| &s.mags2_tau),
        ("overlap2_tau", |s| &s.overlap2_tau),
        ("energy_tau", |s| &s.energy_tau),
    ];
    for (name, field) in fields {
        if samples.iter().any(|s| field(s).len() != n_temps) {
            continue;
        }
        let data = samples
            .iter()
            .flat_map(|s| field(s).iter().copied())
            .collect();
        set_array(py, &moments, name, &[samples.len(), n_temps], data)?;
    }
    per_disorder.set_item("moments", moments)
}

/// FK cluster work, overlap move counters and replica Monte Carlo counters.
fn set_cluster_work<'py>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
    stats: &ClusterStats,
    n_temps: usize,
) -> PyResult<()> {
    if !stats.fk_updates.is_empty() {
        dict.set_item(
            "fk_updates",
            Array1::from(stats.fk_updates.clone()).into_pyarray(py),
        )?;
        dict.set_item(
            "fk_visited_spins",
            Array1::from(stats.fk_visited_spins.clone()).into_pyarray(py),
        )?;
    }
    if !stats.overlap_moves.is_empty() {
        let moves = PyDict::new(py);
        type Counter = fn(&spin_sim::statistics::OverlapMoveCounts) -> u64;
        let counters: [(&str, Counter); 4] = [
            ("groups", |c| c.groups),
            ("moved_sites", |c| c.moved_sites),
            ("counted_groups", |c| c.counted_groups),
            ("active_sites", |c| c.active_sites),
        ];
        for (name, counter) in counters {
            // Modes without group moves (rmc) report zeros.
            let data = stats
                .overlap_moves
                .iter()
                .flat_map(|mode| (0..n_temps).map(move |t| mode.get(t).map_or(0, counter)))
                .collect();
            set_array(
                py,
                &moves,
                name,
                &[stats.overlap_moves.len(), n_temps],
                data,
            )?;
        }
        dict.set_item("overlap_moves", moves)?;
    }
    if !stats.rmc_edges.is_empty() {
        let edges = PyDict::new(py);
        type Counter = fn(&spin_sim::statistics::RmcEdgeCounts) -> u64;
        let counters: [(&str, Counter); 3] = [
            ("proposed", |c| c.proposed),
            ("accepted", |c| c.accepted),
            ("flipped_sites", |c| c.flipped_sites),
        ];
        for (name, counter) in counters {
            let data = stats.rmc_edges.iter().map(counter).collect();
            set_array(py, &edges, name, &[stats.rmc_edges.len()], data)?;
        }
        dict.set_item("rmc_edges", edges)?;
    }
    Ok(())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(boundary_factors, m)?)?;
    m.add_class::<IsingSimulation>()?;
    m.add_class::<potts::PyPotts>()?;
    m.add_class::<xy::PyXySimulation>()?;
    Ok(())
}
