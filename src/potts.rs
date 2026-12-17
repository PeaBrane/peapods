use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use spin_sim::fk_observe::{Annulus, Observer};
use spin_sim::potts::{Algorithm, Potts};

#[pyclass(name = "PottsSimulation")]
pub struct PyPotts(Potts);

struct Series {
    n_open: Vec<usize>,
    n_clusters: Vec<usize>,
    largest_fraction: Vec<f64>,
    s2: Vec<f64>,
    s4: Vec<f64>,
    span: Vec<bool>,
    arm: Vec<bool>,
    partition: Vec<u8>,
    energy: Vec<f64>,
    magnetization: Vec<f64>,
}

impl Series {
    // Allocate before warmup so a bad request cannot partially advance a run.
    fn allocate(draws: usize, marks: usize, arm: bool, spins: bool) -> PyResult<Self> {
        fn buffer<T>(n: usize) -> PyResult<Vec<T>> {
            let mut data = Vec::new();
            data.try_reserve_exact(n).map_err(|_| {
                PyMemoryError::new_err(
                    "sample arrays too large, reduce sweeps or measure less often",
                )
            })?;
            Ok(data)
        }
        Ok(Self {
            n_open: buffer(draws)?,
            n_clusters: buffer(draws)?,
            largest_fraction: buffer(draws)?,
            s2: buffer(draws)?,
            s4: buffer(draws)?,
            span: buffer(draws.saturating_mul(2))?,
            arm: buffer(if arm { draws } else { 0 })?,
            partition: buffer(draws.saturating_mul(marks))?,
            energy: buffer(if spins { draws } else { 0 })?,
            magnetization: buffer(if spins { draws } else { 0 })?,
        })
    }

    fn record(&mut self, observer: &mut Observer, chain: &mut Potts) -> Result<(), String> {
        let sample = observer.sample(chain)?;
        let graph = sample.graph;
        self.n_open.push(graph.n_open);
        self.n_clusters.push(graph.n_clusters);
        self.largest_fraction
            .push(graph.largest as f64 / chain.shape().iter().product::<usize>() as f64);
        self.s2.push(graph.s2);
        self.s4.push(graph.s4);
        self.span.extend(graph.spans);
        self.arm.extend(graph.arm);
        self.partition
            .extend(graph.partition.into_iter().map(|i| i as u8));
        if let Some(spin) = sample.spin {
            self.energy.push(spin.energy);
            self.magnetization.push(spin.magnetization);
        }
        Ok(())
    }

    fn arrays(self, py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
        let result = PyDict::new(py);
        result.set_item("n_open", self.n_open.into_pyarray(py))?;
        result.set_item("n_clusters", self.n_clusters.into_pyarray(py))?;
        result.set_item("span", self.span.into_pyarray(py))?;
        if !self.arm.is_empty() {
            result.set_item("arm", self.arm.into_pyarray(py))?;
        }
        if !self.partition.is_empty() {
            result.set_item("partition", self.partition.into_pyarray(py))?;
        }
        for (name, data) in [
            ("largest_fraction", self.largest_fraction),
            ("s2", self.s2),
            ("s4", self.s4),
            ("energy", self.energy),
            ("magnetization", self.magnetization),
        ] {
            if !data.is_empty() {
                result.set_item(name, data.into_pyarray(py))?;
            }
        }
        Ok(result)
    }
}

// Check signals between batches without calling into Python per update.
fn run(
    py: Python<'_>,
    steps: usize,
    mut update: impl FnMut(usize) -> Result<(), String> + Send,
) -> PyResult<()> {
    for first in (0..steps).step_by(128) {
        py.check_signals()?;
        py.allow_threads(|| {
            for step in first..steps.min(first.saturating_add(128)) {
                update(step)?;
            }
            Ok::<_, String>(())
        })
        .map_err(PyValueError::new_err)?;
    }
    Ok(())
}

#[pymethods]
impl PyPotts {
    #[new]
    fn new(
        shape: [usize; 2],
        periodic: bool,
        q: f64,
        p: f64,
        algorithm: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let method = match algorithm {
            "sw" => Algorithm::Sw,
            "wolff" => Algorithm::Wolff,
            "cm" => Algorithm::Cm,
            "sweeny" => Algorithm::Sweeny,
            _ => return Err(PyValueError::new_err("unknown Potts or FK update")),
        };
        Potts::new(shape, periodic, q, p, method, seed)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    fn shape(&self) -> [usize; 2] {
        self.0.shape()
    }
    #[getter]
    fn periodic(&self) -> bool {
        self.0.periodic()
    }
    #[getter]
    fn q(&self) -> f64 {
        self.0.q()
    }
    #[getter]
    fn p(&self) -> f64 {
        self.0.p()
    }
    #[getter]
    fn steps(&self) -> u64 {
        self.0.steps()
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.0.seed()
    }
    #[getter]
    fn n_edges(&self) -> usize {
        self.0.n_edges()
    }
    #[getter]
    fn algorithm(&self) -> &'static str {
        match self.0.algorithm() {
            Algorithm::Sw => "sw",
            Algorithm::Wolff => "wolff",
            Algorithm::Cm => "cm",
            Algorithm::Sweeny => "sweeny",
        }
    }

    fn bonds<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.0.refresh_bonds();
        self.0.bonds().to_vec().into_pyarray(py)
    }

    fn colors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.0.colors().to_vec().into_pyarray(py)
    }

    fn advance(&mut self, py: Python<'_>, steps: usize) -> PyResult<()> {
        run(py, steps, |_| {
            self.0.step();
            Ok(())
        })
    }

    #[pyo3(signature = (steps, warmup, interval, points, annulus))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        steps: usize,
        warmup: usize,
        interval: usize,
        points: Vec<usize>,
        annulus: Option<Annulus>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if interval == 0 || steps < interval || points.len() > 9 {
            return Err(PyValueError::new_err(
                "require 1 <= interval <= steps and at most 9 marks",
            ));
        }
        let mut observer = Observer::new(self.shape(), self.periodic(), &points, annulus)
            .map_err(PyValueError::new_err)?;
        let mut series = Series::allocate(
            steps / interval,
            points.len(),
            annulus.is_some(),
            !self.0.colors().is_empty(),
        )?;
        self.advance(py, warmup)?;
        run(py, steps, |i| {
            self.0.step();
            if (i + 1).is_multiple_of(interval) {
                series.record(&mut observer, &mut self.0)?;
            }
            Ok(())
        })?;
        series.arrays(py)
    }

    fn checkpoint<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.0.checkpoint())
    }

    #[staticmethod]
    fn from_checkpoint(data: &[u8]) -> PyResult<Self> {
        Potts::from_checkpoint(data)
            .map(Self)
            .map_err(PyValueError::new_err)
    }
}
